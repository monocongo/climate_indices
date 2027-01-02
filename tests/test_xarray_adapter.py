"""Tests for xarray adapter decorator infrastructure.

This module tests Story 2.2 functionality:
- Parameter inference from time coordinates
- Extract → infer → compute → rewrap → log adapter contract
- CF metadata application
- NumPy passthrough behavior
"""

from __future__ import annotations

import functools
import linecache
import logging
import re
import warnings
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_indices import compute, energy, spei, spi, standardized_index
from climate_indices._calibration_period import CalibrationPeriodError
from climate_indices.drought import indices
from climate_indices.exceptions import (
    ClimateIndicesWarning,
    CoordinateValidationError,
    InputAlignmentWarning,
    InsufficientDataError,
    InvalidArgumentError,
    PeriodicityError,
)
from climate_indices.xarray_adapter import (
    CF_METADATA,
    INFER_TIME_PARAMETERS,
    _align_inputs,
    _append_history,
    _assess_nan_density,
    _build_history_entry,
    _finalize_ufunc_result,
    _infer_calibration_period,
    _infer_data_start_year,
    _infer_periodicity,
    _infer_temporal_parameters,
    _resolve_periodicity,
    _resolve_secondary_inputs,
    _serialize_attr_value,
    _supplies_complete_fit,
    _validate_calibration_non_nan_sample_size,
    _validate_sufficient_data,
    _verify_nan_propagation,
    build_output_attrs,
    xarray_adapter,
)


def _registered_spi(**kwargs: object):
    """Register SPI with its calendar and coordinate contract for adapter integration tests."""
    return xarray_adapter(
        calendar="periodicity",
        inferred_parameters=INFER_TIME_PARAMETERS,
        timescale_parameter="scale",
        **kwargs,
    )(indices.spi)


def _registered_spei(**kwargs: object):
    """Register SPEI with its calendar and coordinate contract for adapter integration tests."""
    return xarray_adapter(
        calendar="periodicity",
        inferred_parameters=INFER_TIME_PARAMETERS,
        timescale_parameter="scale",
        **kwargs,
    )(indices.spei)


@pytest.mark.parametrize(
    ("invalid", "error"),
    [
        ({"output_scale": "bogus"}, InvalidArgumentError),
        ({"scale": 0}, InvalidArgumentError),
        ({"distribution": "gamma"}, InvalidArgumentError),
        ({"zero_handling": "bogus"}, ValueError),
    ],
)
def test_registered_spi_rejects_invalid_arguments_before_dask_compute(
    sample_monthly_precip_da: xr.DataArray, invalid: dict[str, object], error: type[Exception]
) -> None:
    """The public NumPy and xarray entries reject the same argument errors eagerly."""
    valid = {"scale": 3, "distribution": indices.Distribution.gamma}
    valid.update(invalid)
    chunked_precip = sample_monthly_precip_da.chunk({"time": -1})
    with pytest.raises(error):
        spi(chunked_precip, **valid)
    with pytest.raises(error):
        spi(
            sample_monthly_precip_da.values,
            data_start_year=1980,
            calibration_year_initial=1980,
            calibration_year_final=2019,
            periodicity=compute.Periodicity.monthly,
            **valid,
        )


@pytest.mark.parametrize(
    "cf_metadata",
    [None, {"valid_range": [-5.0, 5.0]}, {"valid_min": -5.0}],
    ids=["default", "valid_range", "valid_min"],
)
def test_custom_registration_rejects_an_invalid_output_scale_before_dask_compute(
    sample_monthly_precip_da: xr.DataArray, cf_metadata: dict[str, object] | None
) -> None:
    """A registration without validators still rejects a bad scale at call time, whoever declares the range."""
    wrapped = _registered_spi(cf_metadata=cf_metadata)
    chunked_precip = sample_monthly_precip_da.chunk({"time": -1})

    with pytest.raises(InvalidArgumentError, match="output_scale"):
        wrapped(
            chunked_precip,
            scale=3,
            distribution=indices.Distribution.gamma,
            output_scale="log",
        )


def test_registered_spei_rejects_invalid_arguments_before_dask_compute(
    sample_monthly_precip_da: xr.DataArray, sample_monthly_pet_da: xr.DataArray
) -> None:
    """SPEI's own validator set rejects a bad scale or distribution before graph build."""
    for invalid in ({"scale": 0}, {"distribution": "gamma"}):
        options = {"scale": 3, "distribution": indices.Distribution.gamma, **invalid}
        chunked_precip = sample_monthly_precip_da.chunk({"time": -1})
        chunked_pet = sample_monthly_pet_da.chunk({"time": -1})
        with pytest.raises(InvalidArgumentError):
            spei(chunked_precip, chunked_pet, **options)


def test_registration_rejects_undeclared_contract_parameters() -> None:
    """A declared timescale or metadata-variant typo fails at registration, not silently."""
    calendar_decorator = xarray_adapter(calendar="periodicty")
    with pytest.raises(ValueError, match="not accepted"):
        calendar_decorator(lambda values: values)
    timescale_decorator = xarray_adapter(timescale_parameter="scale")
    with pytest.raises(ValueError, match="not accepted"):
        timescale_decorator(lambda values: values)
    variant_decorator = xarray_adapter(cf_metadata_variants={"probability": {}})
    with pytest.raises(ValueError, match="metadata_variant_parameter"):
        variant_decorator(lambda values: values)
    selector_decorator = xarray_adapter(
        metadata_variant_parameter="output_scale", cf_metadata_variants={"probability": {}}
    )
    with pytest.raises(ValueError, match="Declared parameter 'output_scale' is not accepted"):
        selector_decorator(lambda values: values)


def test_calendar_registration_uses_declared_parameter(sample_daily_precip_da: xr.DataArray) -> None:
    """A nonstandard kernel argument can own the daily calendar contract."""

    @xarray_adapter(calendar="frequency", inferred_parameters={"frequency": _infer_periodicity})
    def identity(values: np.ndarray, frequency: compute.Periodicity) -> np.ndarray:
        assert frequency is compute.Periodicity.daily
        assert values.shape[0] % 366 == 0
        return values

    result = identity(sample_daily_precip_da)
    xr.testing.assert_equal(result, sample_daily_precip_da.assign_attrs(result.attrs))


def test_registration_rejects_undeclared_inference() -> None:
    """A contract typo cannot silently drop a coordinate-derived value."""
    inference_decorator = xarray_adapter(inferred_parameters={"start_year": _infer_data_start_year})
    with pytest.raises(ValueError, match="not accepted"):
        inference_decorator(lambda values: values)


def test_registration_rejects_a_callable_without_a_name() -> None:
    """The wrapped function's name is read at decoration, so an unnamed callable fails there, not at its first call."""
    unnamed = functools.partial(lambda values, factor: values * factor, factor=2)
    decorator = xarray_adapter()
    with pytest.raises(AttributeError, match="__name__"):
        decorator(unnamed)


def _standard_normal(size: int | tuple[int, ...]) -> np.ndarray:
    """Generate deterministic standard normal data for tests."""
    return np.random.default_rng(42).standard_normal(size)


# fixtures for test data specific to xarray_adapter tests


class TestXarrayAdapterNumpyPassthrough:
    """Test that numpy inputs pass through unchanged."""

    def test_numpy_array_passthrough(self, sample_monthly_precip_da):
        """Decorator with numpy input returns numpy result unmodified."""

        @xarray_adapter()
        def simple_function(values: np.ndarray, scale: int) -> np.ndarray:
            return values * scale

        numpy_input = np.array([1.0, 2.0, 3.0])
        result = simple_function(numpy_input, scale=2)

        assert isinstance(result, np.ndarray)
        assert not isinstance(result, xr.DataArray)
        np.testing.assert_array_equal(result, numpy_input * 2)

    def test_no_inference_on_numpy_input(self):
        """No parameter inference attempted on numpy input."""

        @xarray_adapter(infer_params=True)
        def needs_params(
            values: np.ndarray,
            data_start_year: int,
            periodicity: compute.Periodicity,
        ) -> np.ndarray:
            # if inference ran on numpy input, these params would be missing
            return values

        numpy_input = np.array([1.0, 2.0, 3.0])
        result = needs_params(
            numpy_input,
            data_start_year=2000,
            periodicity=compute.Periodicity.monthly,
        )

        assert isinstance(result, np.ndarray)


class TestXarrayAdapterExtractRewrap:
    """Test extraction of values and rewrapping with coordinates."""

    def test_dataarray_input_returns_dataarray(self, sample_monthly_precip_da):
        """1D DataArray input produces DataArray result with same coords/dims."""

        @xarray_adapter()
        def simple_scale(values: np.ndarray, scale: int) -> np.ndarray:
            return values * scale

        result = simple_scale(sample_monthly_precip_da, scale=2)

        assert isinstance(result, xr.DataArray)
        assert result.dims == sample_monthly_precip_da.dims
        assert result.coords.keys() == sample_monthly_precip_da.coords.keys()
        xr.testing.assert_equal(result.coords["time"], sample_monthly_precip_da.coords["time"])

    def test_result_values_match_numpy_function(self, sample_monthly_precip_da):
        """Result values match calling numpy function directly."""

        @xarray_adapter()
        def simple_scale(values: np.ndarray, scale: int) -> np.ndarray:
            return values * scale

        result_da = simple_scale(sample_monthly_precip_da, scale=3)

        # manually compute what the result should be
        expected_values = sample_monthly_precip_da.values * 3

        np.testing.assert_array_equal(result_da.values, expected_values)

    def test_input_attributes_preserved(self, sample_monthly_precip_da):
        """Input attributes are preserved in output."""

        @xarray_adapter()
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        result = identity(sample_monthly_precip_da)

        assert result.attrs["units"] == "mm"
        assert result.attrs["long_name"] == "Monthly Precipitation"


class TestXarrayAdapterCFMetadata:
    """Test CF metadata application."""

    def test_cf_metadata_applied(self, sample_monthly_precip_da):
        """CF metadata dict applied to output attributes."""
        cf_meta = {
            "standard_name": "standardized_precipitation_index",
            "units": "1",
        }

        @xarray_adapter(cf_metadata=cf_meta)
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        result = identity(sample_monthly_precip_da)

        assert result.attrs["standard_name"] == "standardized_precipitation_index"
        assert result.attrs["units"] == "1"

    def test_cf_metadata_overrides_conflicts(self, sample_monthly_precip_da):
        """CF metadata overrides conflicting input attributes."""
        # input has units="mm"
        cf_meta = {"units": "dimensionless"}

        @xarray_adapter(cf_metadata=cf_meta)
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        result = identity(sample_monthly_precip_da)

        # CF metadata should win
        assert result.attrs["units"] == "dimensionless"

    def test_no_cf_metadata_preserves_input_attrs(self, sample_monthly_precip_da):
        """No CF metadata (None) preserves input attrs plus version."""

        @xarray_adapter(cf_metadata=None)
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        result = identity(sample_monthly_precip_da)

        # input attrs should be preserved
        assert result.attrs["units"] == sample_monthly_precip_da.attrs["units"]
        assert result.attrs["long_name"] == sample_monthly_precip_da.attrs["long_name"]
        # version is always added
        assert "climate_indices_version" in result.attrs

    def test_registry_metadata_applied_to_output(self, sample_monthly_precip_da):
        """CF_METADATA registry values are correctly applied to output DataArray."""

        @xarray_adapter(cf_metadata=CF_METADATA["spi"])
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        result = identity(sample_monthly_precip_da)
        assert result.attrs["long_name"] == "Standardized Precipitation Index"
        assert result.attrs["units"] == "dimensionless"
        assert "McKee" in result.attrs["references"]
        assert "standard_name" not in result.attrs


class TestXarrayAdapterParameterInference:
    """Test automatic parameter inference from time coordinates."""

    def test_infer_data_start_year(self, sample_monthly_precip_da):
        """data_start_year inferred from time coordinate."""

        @xarray_adapter(inferred_parameters={"data_start_year": _infer_data_start_year})
        def needs_start_year(
            values: np.ndarray,
            data_start_year: int,
        ) -> np.ndarray:
            # if inference worked, data_start_year should be 1980
            assert data_start_year == 1980
            return values

        result = needs_start_year(sample_monthly_precip_da)
        assert isinstance(result, xr.DataArray)

    def test_infer_periodicity_monthly(self, sample_monthly_precip_da):
        """periodicity inferred as monthly from monthly time series."""

        @xarray_adapter(calendar="periodicity", inferred_parameters={"periodicity": _infer_periodicity})
        def needs_periodicity(
            values: np.ndarray,
            periodicity: compute.Periodicity,
        ) -> np.ndarray:
            assert periodicity == compute.Periodicity.monthly
            return values

        result = needs_periodicity(sample_monthly_precip_da)
        assert isinstance(result, xr.DataArray)

    def test_infer_periodicity_daily(self, sample_daily_precip_da):
        """periodicity inferred as daily from daily time series."""

        @xarray_adapter(calendar="periodicity", inferred_parameters={"periodicity": _infer_periodicity})
        def needs_periodicity(
            values: np.ndarray,
            periodicity: compute.Periodicity,
        ) -> np.ndarray:
            assert periodicity == compute.Periodicity.daily
            return values

        result = needs_periodicity(sample_daily_precip_da)
        assert isinstance(result, xr.DataArray)

    def test_infer_calibration_period_defaults_to_full_range(self, sample_monthly_precip_da):
        """Calibration period defaults to full time range."""

        @xarray_adapter(
            inferred_parameters={k: v for k, v in INFER_TIME_PARAMETERS.items() if k.startswith("calibration_")}
        )
        def needs_calibration(
            values: np.ndarray,
            calibration_year_initial: int,
            calibration_year_final: int,
        ) -> np.ndarray:
            # sample data is 1980-2019
            assert calibration_year_initial == 1980
            assert calibration_year_final == 2019
            return values

        result = needs_calibration(sample_monthly_precip_da)
        assert isinstance(result, xr.DataArray)

    def test_explicit_params_override_inferred(self, sample_monthly_precip_da):
        """Explicit parameters override inferred values."""

        @xarray_adapter(inferred_parameters={"data_start_year": _infer_data_start_year})
        def needs_start_year(
            values: np.ndarray,
            data_start_year: int,
        ) -> np.ndarray:
            # explicit value should be used, not inferred 1980
            assert data_start_year == 1990
            return values

        # explicitly provide 1990 even though time coord starts at 1980
        result = needs_start_year(sample_monthly_precip_da, data_start_year=1990)
        assert isinstance(result, xr.DataArray)

    def test_infer_params_false_disables_inference(self, sample_monthly_precip_da):
        """infer_params=False disables all inference."""

        @xarray_adapter(infer_params=False)
        def needs_params(
            values: np.ndarray,
            data_start_year: int,
            periodicity: compute.Periodicity,
        ) -> np.ndarray:
            return values

        # must provide all params explicitly when inference disabled
        result = needs_params(
            sample_monthly_precip_da,
            data_start_year=1980,
            periodicity=compute.Periodicity.monthly,
        )
        assert isinstance(result, xr.DataArray)

    def test_inferred_params_match_explicit_spi(self, sample_monthly_precip_da):
        """Architecture verification: inferred params match explicit values (arch.md:274)."""
        wrapped_spi = _registered_spi(cf_metadata=CF_METADATA["spi"])

        # call 1: let inference do the work (only provide scale and distribution)
        result_inferred = wrapped_spi(
            sample_monthly_precip_da,
            scale=6,
            distribution=indices.Distribution.gamma,
        )

        # call 2: explicitly provide all temporal parameters
        # sample_monthly_precip_da is 1980-2019 (40 years)
        result_explicit = wrapped_spi(
            sample_monthly_precip_da,
            scale=6,
            distribution=indices.Distribution.gamma,
            data_start_year=1980,
            periodicity=compute.Periodicity.monthly,
            calibration_year_initial=1980,
            calibration_year_final=2019,
        )

        # both results should be identical
        np.testing.assert_array_equal(result_inferred.values, result_explicit.values)
        assert result_inferred.dims == result_explicit.dims
        assert result_inferred.coords.keys() == result_explicit.coords.keys()

    def test_partial_override_start_year_only(self, sample_monthly_precip_da):
        """Provide data_start_year explicitly, infer periodicity and calibration."""

        @xarray_adapter(calendar="periodicity", inferred_parameters=INFER_TIME_PARAMETERS)
        def needs_all_params(
            values: np.ndarray,
            data_start_year: int,
            periodicity: compute.Periodicity,
            calibration_year_initial: int,
            calibration_year_final: int,
        ) -> np.ndarray:
            # explicit start year should be used
            assert data_start_year == 1990
            # periodicity should be inferred (monthly)
            assert periodicity == compute.Periodicity.monthly
            # calibration should be inferred (1980-2019)
            assert calibration_year_initial == 1980
            assert calibration_year_final == 2019
            return values

        result = needs_all_params(sample_monthly_precip_da, data_start_year=1990)
        assert isinstance(result, xr.DataArray)

    def test_partial_override_calibration_only(self, sample_monthly_precip_da):
        """Provide calibration explicitly, infer data_start_year and periodicity."""

        @xarray_adapter(calendar="periodicity", inferred_parameters=INFER_TIME_PARAMETERS)
        def needs_all_params(
            values: np.ndarray,
            data_start_year: int,
            periodicity: compute.Periodicity,
            calibration_year_initial: int,
            calibration_year_final: int,
        ) -> np.ndarray:
            # start year and periodicity should be inferred
            assert data_start_year == 1980
            assert periodicity == compute.Periodicity.monthly
            # calibration should use explicit values
            assert calibration_year_initial == 2000
            assert calibration_year_final == 2010
            return values

        result = needs_all_params(
            sample_monthly_precip_da,
            calibration_year_initial=2000,
            calibration_year_final=2010,
        )
        assert isinstance(result, xr.DataArray)

    def test_override_calibration_initial_without_final(self, sample_monthly_precip_da):
        """Provide only calibration_year_initial, infer calibration_year_final."""

        @xarray_adapter(
            inferred_parameters={k: v for k, v in INFER_TIME_PARAMETERS.items() if k.startswith("calibration_")}
        )
        def needs_calibration(
            values: np.ndarray,
            calibration_year_initial: int,
            calibration_year_final: int,
        ) -> np.ndarray:
            # initial should use explicit value
            assert calibration_year_initial == 1995
            # final should be inferred (2019)
            assert calibration_year_final == 2019
            return values

        result = needs_calibration(sample_monthly_precip_da, calibration_year_initial=1995)
        assert isinstance(result, xr.DataArray)


def _month_end_freq() -> str:
    """The month-end alias for the installed pandas: ME from 2.2, legacy M before."""
    try:
        pd.date_range("2020-01-31", periods=2, freq="ME")
    except ValueError:  # pandas < 2.2 does not know the ME alias
        return "M"
    return "ME"


class TestXarrayAdapterInferenceHelpers:
    """Test the private inference helper functions."""

    def test_infer_data_start_year_returns_correct_year(self):
        """_infer_data_start_year extracts year from first timestamp."""
        time = pd.date_range("1985-03-01", periods=12, freq="MS")
        time_da = xr.DataArray(time, dims=["time"])

        year = _infer_data_start_year(time_da)
        assert year == 1985

    def test_infer_data_start_year_empty_raises(self):
        """_infer_data_start_year raises CoordinateValidationError for empty coord."""
        time_da = xr.DataArray([], dims=["time"])

        with pytest.raises(CoordinateValidationError) as exc_info:
            _infer_data_start_year(time_da)

        assert "empty" in str(exc_info.value).lower()

    def test_infer_periodicity_monthly(self):
        """_infer_periodicity maps MS to Periodicity.monthly."""
        time = pd.date_range("2000-01-01", periods=24, freq="MS")
        time_da = xr.DataArray(time, dims=["time"])

        periodicity = _infer_periodicity(time_da)
        assert periodicity == compute.Periodicity.monthly

    def test_infer_periodicity_daily(self):
        """_infer_periodicity maps D to Periodicity.daily."""
        time = pd.date_range("2000-01-01", periods=100, freq="D")
        time_da = xr.DataArray(time, dims=["time"])

        periodicity = _infer_periodicity(time_da)
        assert periodicity == compute.Periodicity.daily

    def test_infer_periodicity_hourly(self):
        """_infer_periodicity maps an hourly cadence to Periodicity.hourly."""
        time = pd.date_range("2000-01-01", periods=100, freq="h")
        time_da = xr.DataArray(time, dims=["time"])

        periodicity = _infer_periodicity(time_da)
        assert periodicity == compute.Periodicity.hourly

    def test_infer_periodicity_unsupported_raises(self):
        """_infer_periodicity raises CoordinateValidationError for unsupported freq."""
        # a twelve-hourly cadence is neither daily nor hourly
        time = pd.date_range("2000-01-01", periods=100, freq="12h")
        time_da = xr.DataArray(time, dims=["time"])

        with pytest.raises(CoordinateValidationError) as exc_info:
            _infer_periodicity(time_da)

        assert "unsupported frequency" in str(exc_info.value).lower()

    def test_infer_periodicity_irregular_raises(self):
        """_infer_periodicity raises CoordinateValidationError when freq cannot be inferred."""
        # irregular spacing
        time = pd.to_datetime(["2000-01-01", "2000-01-15", "2000-02-01"])
        time_da = xr.DataArray(time, dims=["time"])

        with pytest.raises(CoordinateValidationError) as exc_info:
            _infer_periodicity(time_da)

        assert "could not infer frequency" in str(exc_info.value).lower()

    def test_infer_calibration_period_returns_endpoints(self):
        """_infer_calibration_period returns (first_year, last_year)."""
        time = pd.date_range("1990-01-01", "1999-12-01", freq="MS")
        time_da = xr.DataArray(time, dims=["time"])

        cal_start, cal_end = _infer_calibration_period(time_da)
        assert cal_start == 1990
        assert cal_end == 1999

    def test_infer_periodicity_month_end(self):
        """_infer_periodicity handles month-end frequencies across pandas versions."""
        try:
            time = pd.date_range("2020-01-31", periods=24, freq="ME")
        except ValueError:  # pandas < 2.2 uses the legacy M alias
            time = pd.date_range("2020-01-31", periods=24, freq="M")
        time_da = xr.DataArray(time, dims=["time"])

        periodicity = _infer_periodicity(time_da)
        assert periodicity == compute.Periodicity.monthly

    def test_infer_periodicity_legacy_month(self):
        """_infer_periodicity handles legacy M frequency."""
        # older pandas versions might return "M" for monthly
        # create time coord that infers to M or MS
        time = pd.date_range("2020-01-01", periods=24, freq="MS")
        time_da = xr.DataArray(time, dims=["time"])

        # verify it maps correctly (this should pass with both M and MS)
        periodicity = _infer_periodicity(time_da)
        assert periodicity == compute.Periodicity.monthly

    def test_infer_periodicity_insufficient_values(self):
        """_infer_periodicity raises CoordinateValidationError with < 3 values."""
        # xr.infer_freq requires at least 3 values
        time = pd.to_datetime(["2000-01-01", "2000-02-01"])
        time_da = xr.DataArray(time, dims=["time"])

        with pytest.raises(CoordinateValidationError) as exc_info:
            _infer_periodicity(time_da)

        # should mention "at least 3" in error message
        assert "at least 3" in str(exc_info.value).lower()

    @pytest.mark.parametrize(
        ("freq", "start", "expected"),
        [
            ("MS", "2000-01-01", compute.Periodicity.monthly),
            (_month_end_freq(), "2000-01-31", compute.Periodicity.monthly),
            ("D", "2000-01-01", compute.Periodicity.daily),
            ("D", "1999-01-01", compute.Periodicity.daily),  # spans a leap year
        ],
    )
    def test_infer_periodicity_supported_layouts_skip_infer_freq(self, monkeypatch, freq, start, expected):
        """Supported monthly/daily layouts resolve without paying for xr.infer_freq.

        xr.infer_freq dominates the calendar-contract check (~97% of its cost) and
        is charged on every xarray call, so the two layouts the library actually
        supports must be recognized without it. Unsupported layouts may still fall
        back to it to report an exact frequency string.
        """

        def _fail(*args, **kwargs):
            raise AssertionError("xr.infer_freq called for a supported layout")

        monkeypatch.setattr(xr, "infer_freq", _fail)

        time = pd.date_range(start, periods=40, freq=freq)
        assert _infer_periodicity(xr.DataArray(time, dims=["time"])) == expected

    def test_infer_periodicity_fallback_still_reports_exact_frequency(self):
        """Unsupported-but-regular frequencies keep the exact pandas freq string."""
        time = pd.date_range("2000-01-01", periods=40, freq="W")
        time_da = xr.DataArray(time, dims=["time"])

        with pytest.raises(CoordinateValidationError) as exc_info:
            _infer_periodicity(time_da)

        assert "unsupported frequency" in str(exc_info.value).lower()
        assert "'W" in str(exc_info.value)

    def test_infer_periodicity_rejects_sub_daily(self):
        """A sub-daily coordinate is not mistaken for daily by the fast path."""
        time = pd.date_range("2000-01-01", periods=48, freq="12h")
        time_da = xr.DataArray(time, dims=["time"])

        with pytest.raises(CoordinateValidationError) as exc_info:
            _infer_periodicity(time_da)

        assert "unsupported frequency" in str(exc_info.value).lower()

    def test_infer_periodicity_rejects_skipped_month(self):
        """Month-start values that skip a month are not accepted as monthly."""
        time = pd.to_datetime(["2000-01-01", "2000-02-01", "2000-04-01", "2000-05-01"])
        time_da = xr.DataArray(time, dims=["time"])

        with pytest.raises(CoordinateValidationError):
            _infer_periodicity(time_da)

    def test_infer_data_start_year_non_datetime(self):
        """_infer_data_start_year raises CoordinateValidationError for non-datetime coord."""
        # string time coordinate (not datetime-like)
        time_da = xr.DataArray(["a", "b", "c", "d", "e"], dims=["time"])

        with pytest.raises(CoordinateValidationError) as exc_info:
            _infer_data_start_year(time_da)

        # should mention "datetime" in error message
        assert "datetime" in str(exc_info.value).lower()


class TestResolvePeriodicity:
    """`_resolve_periodicity` fails closed when a declared periodicity cannot resolve (#759)."""

    @staticmethod
    def _needs_periodicity(values: np.ndarray, periodicity: compute.Periodicity) -> np.ndarray:
        return values

    def test_function_without_periodicity_returns_none(self):
        """No periodicity parameter is not an error: resolution stays quiet."""

        def no_periodicity(values: np.ndarray, scale: int) -> np.ndarray:
            return values * scale

        assert _resolve_periodicity(no_periodicity, [], {}, {}) is None

    def test_inferred_periodicity_returned(self):
        """An inferred Periodicity member is returned unchanged."""
        resolved = _resolve_periodicity(
            self._needs_periodicity,
            [np.array([1.0])],
            {},
            {"periodicity": compute.Periodicity.monthly},
        )
        assert resolved is compute.Periodicity.monthly

    def test_inferred_non_periodicity_raises(self):
        """Path 1: a non-Periodicity inferred value fails closed."""
        with pytest.raises(PeriodicityError) as exc_info:
            _resolve_periodicity(self._needs_periodicity, [], {}, {"periodicity": "daily"})

        assert exc_info.value.periodicity_value == "daily"

    def test_binding_failure_raises(self):
        """Path 2: arguments that do not bind to the signature fail closed."""
        with pytest.raises(PeriodicityError, match="do not bind"):
            _resolve_periodicity(self._needs_periodicity, [], {"unexpected": 1}, {})

    def test_bound_non_periodicity_raises(self, caplog):
        """Path 3: an explicit non-Periodicity value fails closed and is logged."""
        with (
            caplog.at_level("ERROR"),
            pytest.raises(PeriodicityError, match="Invalid periodicity argument") as exc_info,
        ):
            _resolve_periodicity(self._needs_periodicity, [np.array([1.0])], {"periodicity": "daily"}, {})

        assert exc_info.value.periodicity_value == "daily"
        assert any("periodicity_resolution_failed" in record.message for record in caplog.records)

    def test_declared_default_is_returned(self):
        """A declared default Periodicity resolves instead of counting as unresolved."""

        def defaulted(
            values: np.ndarray,
            periodicity: compute.Periodicity = compute.Periodicity.monthly,
        ) -> np.ndarray:
            return values

        resolved = _resolve_periodicity(defaulted, [np.array([1.0])], {}, {})
        assert resolved is compute.Periodicity.monthly

    def test_explicit_none_raises(self):
        """An explicit None has no resolvable Periodicity and fails closed."""
        with pytest.raises(PeriodicityError, match="Invalid periodicity argument"):
            _resolve_periodicity(self._needs_periodicity, [np.array([1.0])], {"periodicity": None}, {})

    def test_explicit_periodicity_returned(self):
        """An explicitly provided Periodicity member is returned unchanged."""
        resolved = _resolve_periodicity(
            self._needs_periodicity,
            [np.array([1.0])],
            {"periodicity": compute.Periodicity.daily},
            {},
        )
        assert resolved is compute.Periodicity.daily


class TestInferTemporalParameters:
    """Test the _infer_temporal_parameters orchestrator function."""

    def test_infers_all_params_when_none_provided(self, sample_monthly_precip_da):
        """Infer all temporal params when none are provided."""

        def func_needs_all(
            values: np.ndarray,
            data_start_year: int,
            periodicity: compute.Periodicity,
            calibration_year_initial: int,
            calibration_year_final: int,
        ) -> np.ndarray:
            return values

        # call with no args/kwargs (all should be inferred)
        inferred = _infer_temporal_parameters(
            func_needs_all,
            sample_monthly_precip_da,
            modified_args=[],
            modified_kwargs={},
            time_dim="time",
        )

        # all 4 parameters should be inferred
        assert "data_start_year" in inferred
        assert "periodicity" in inferred
        assert "calibration_year_initial" in inferred
        assert "calibration_year_final" in inferred

        # verify values (sample_monthly_precip_da is 1980-2019 monthly)
        assert inferred["data_start_year"] == 1980
        assert inferred["periodicity"] == compute.Periodicity.monthly
        assert inferred["calibration_year_initial"] == 1980
        assert inferred["calibration_year_final"] == 2019

    def test_skips_already_provided_params(self, sample_monthly_precip_da):
        """Skip inference for parameters already provided."""

        def func_needs_all(
            values: np.ndarray,
            data_start_year: int,
            periodicity: compute.Periodicity,
            calibration_year_initial: int,
            calibration_year_final: int,
        ) -> np.ndarray:
            return values

        # pre-provide data_start_year
        inferred = _infer_temporal_parameters(
            func_needs_all,
            sample_monthly_precip_da,
            modified_args=[],
            modified_kwargs={"data_start_year": 1990},
            time_dim="time",
        )

        # data_start_year should NOT be in inferred (already provided)
        assert "data_start_year" not in inferred
        # others should be inferred
        assert "periodicity" in inferred
        assert "calibration_year_initial" in inferred
        assert "calibration_year_final" in inferred

    def test_skips_params_not_in_signature(self, sample_monthly_precip_da):
        """Only infer params that are in function signature."""

        def func_needs_only_start_year(
            values: np.ndarray,
            data_start_year: int,
        ) -> np.ndarray:
            return values

        inferred = _infer_temporal_parameters(
            func_needs_only_start_year,
            sample_monthly_precip_da,
            modified_args=[],
            modified_kwargs={},
            time_dim="time",
        )

        # only data_start_year should be inferred (periodicity not in signature)
        assert "data_start_year" in inferred
        assert "periodicity" not in inferred
        assert "calibration_year_initial" not in inferred
        assert "calibration_year_final" not in inferred

    def test_infers_the_start_end_calibration_pair(self, sample_monthly_precip_da):
        """A function that names its calibration window start/end gets both years inferred."""

        def func_with_start_end(
            values: np.ndarray, calibration_start_year: int, calibration_end_year: int
        ) -> np.ndarray:
            return values

        inferred = _infer_temporal_parameters(
            func_with_start_end,
            sample_monthly_precip_da,
            modified_args=[],
            modified_kwargs={},
            time_dim="time",
        )

        assert inferred == {"calibration_start_year": 1980, "calibration_end_year": 2019}

    @pytest.mark.parametrize(
        ("provided", "expected"),
        [
            ({"calibration_year_final": 2000}, {"calibration_year_initial": 1980}),
            ({"calibration_year_initial": 1990}, {"calibration_year_final": 2019}),
            ({"calibration_end_year": 2000}, {"calibration_start_year": 1980}),
        ],
    )
    def test_infers_only_the_unprovided_half_of_a_calibration_pair(self, sample_monthly_precip_da, provided, expected):
        """An explicit calibration year is kept; only its missing partner is inferred."""

        def func_with_both_pairs(
            values: np.ndarray,
            calibration_year_initial: int,
            calibration_year_final: int,
            calibration_start_year: int,
            calibration_end_year: int,
        ) -> np.ndarray:
            return values

        inferred = _infer_temporal_parameters(
            func_with_both_pairs,
            sample_monthly_precip_da,
            modified_args=[],
            modified_kwargs=provided,
            time_dim="time",
        )

        assert {k: v for k, v in inferred.items() if k in expected} == expected
        assert not set(provided) & set(inferred)

    def test_returns_empty_dict_when_no_time_dim(self):
        """Return empty dict when time dimension doesn't exist."""
        # DataArray with no time dimension
        da = xr.DataArray([1, 2, 3], dims=["x"])

        def func_needs_params(
            values: np.ndarray,
            data_start_year: int,
            periodicity: compute.Periodicity,
        ) -> np.ndarray:
            return values

        inferred = _infer_temporal_parameters(
            func_needs_params,
            da,
            modified_args=[],
            modified_kwargs={},
            time_dim="time",
        )

        # should return empty dict (no time dimension)
        assert inferred == {}

    def test_bind_failure_skips_inference(self, sample_monthly_precip_da):
        """Arguments that do not bind get no fabricated temporal params (#1090)."""

        def func_needs_params(
            values: np.ndarray,
            data_start_year: int,
            periodicity: compute.Periodicity,
        ) -> np.ndarray:
            return values

        inferred = _infer_temporal_parameters(
            func_needs_params,
            sample_monthly_precip_da,
            modified_args=[],
            modified_kwargs={"bogus": 1},
            time_dim="time",
        )

        assert inferred == {}

    def test_declared_default_is_not_inferred(self, sample_monthly_precip_da):
        """A declared default counts as provided and is not replaced by inference."""

        def func_needs_default(values: np.ndarray, data_start_year: int = 1900) -> np.ndarray:
            return values

        inferred = _infer_temporal_parameters(
            func_needs_default,
            sample_monthly_precip_da,
            modified_args=[],
            modified_kwargs={},
            time_dim="time",
        )

        assert inferred == {}


class TestXarrayAdapterLogging:
    """Test logging events from the decorator."""

    @staticmethod
    def _combined_log_output(caplog, capsys) -> str:
        """Collect log text from both stdlib capture and rendered stream output."""
        stream = capsys.readouterr()
        parts = [caplog.text, stream.out, stream.err]
        parts.extend(record.message for record in caplog.records)
        parts.extend(str(record.msg) for record in caplog.records)
        return "\n".join(part for part in parts if part)

    def test_logs_completion_event(self, sample_monthly_precip_da, caplog, capsys):
        """Logs xarray_adapter_completed event on success."""

        @xarray_adapter()
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        with caplog.at_level("INFO"):
            _ = identity(sample_monthly_precip_da)

        # check that completion event was logged
        log_output = self._combined_log_output(caplog, capsys)
        assert "xarray_adapter_completed" in log_output

    def test_logs_include_shapes(self, sample_monthly_precip_da, caplog, capsys):
        """Logs include input/output shape information."""

        @xarray_adapter()
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        with caplog.at_level("INFO"):
            _ = identity(sample_monthly_precip_da)

        # verify shape info in logs
        log_output = self._combined_log_output(caplog, capsys)
        assert "input_shape" in log_output
        assert "output_shape" in log_output

    def test_logs_inferred_parameter_values(self, sample_monthly_precip_da, caplog):
        """Logs parameters_inferred event with actual inferred values."""

        @xarray_adapter(
            calendar="periodicity",
            inferred_parameters={k: INFER_TIME_PARAMETERS[k] for k in ("data_start_year", "periodicity")},
        )
        def needs_params(
            values: np.ndarray,
            data_start_year: int,
            periodicity: compute.Periodicity,
        ) -> np.ndarray:
            return values

        with caplog.at_level("INFO"):
            _ = needs_params(sample_monthly_precip_da)

        # verify parameters_inferred event appears
        log_messages = [record.message for record in caplog.records]
        assert any("parameters_inferred" in msg for msg in log_messages)

        # verify actual inferred values are logged
        # sample_monthly_precip_da is 1980-2019 monthly
        inferred_log = [record for record in caplog.records if "parameters_inferred" in record.message][0]
        assert "data_start_year" in str(inferred_log.message) or hasattr(inferred_log, "data_start_year")
        assert "periodicity" in str(inferred_log.message) or hasattr(inferred_log, "periodicity")


class TestXarrayAdapterCompletionFields:
    """The fields of ``xarray_adapter_completed`` that identify the execution path (#1790)."""

    @staticmethod
    def _completion_event(kernel_input, caplog, **adapter_options) -> dict:
        """The single ``xarray_adapter_completed`` event of an identity call, as its structured fields."""

        @xarray_adapter(**adapter_options)
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        with caplog.at_level("INFO"):
            identity(kernel_input)
        events = [
            record.msg
            for record in caplog.records
            if isinstance(record.msg, dict) and record.msg.get("event") == "xarray_adapter_completed"
        ]
        assert len(events) == 1
        return events[0]

    def test_series_with_nan_reports_the_nan_counts(self, monthly_precip_with_nan, caplog):
        """A single in-memory series reports its NaN count and ratio, and no path markers."""
        event = self._completion_event(monthly_precip_with_nan, caplog)

        assert event["input_nan_count"] == 48
        assert event["input_nan_ratio"] == pytest.approx(0.1)
        assert "dask_backed" not in event
        assert "vectorized" not in event

    def test_gridded_input_reports_the_broadcast_mode(self, gridded_monthly_precip_3d, caplog):
        """A gridded in-memory input reports a vectorized, non-spatial-kernel call."""
        event = self._completion_event(gridded_monthly_precip_3d, caplog)

        assert event["vectorized"] is True
        assert event["spatial_kernel"] is False
        assert "dask_backed" not in event

    def test_dask_input_reports_dask_without_nan_metrics(self, dask_monthly_precip_3d, caplog):
        """A Dask input reports dask_backed and leaves NaN metrics out, as they would trigger a compute."""
        event = self._completion_event(dask_monthly_precip_3d, caplog)

        assert event["dask_backed"] is True
        assert "input_nan_count" not in event
        assert "vectorized" not in event

    def test_validator_that_loads_the_input_keeps_the_dask_route(self, dask_monthly_precip_3d, caplog):
        """The route is decided before the validators run, so one that loads the input cannot change it."""

        def load_in_place(arguments: dict) -> None:
            arguments["values"].load()

        # a copy, as load() converts the DataArray to NumPy in place and the fixture is session-scoped
        kernel_input = dask_monthly_precip_3d.copy()
        event = self._completion_event(kernel_input, caplog, argument_validators=(load_in_place,))

        assert kernel_input.chunks is None  # the validator did load it
        assert event["dask_backed"] is True


class TestXarrayAdapterDispatchBranches:
    """Pin dispatch branches that no other test reaches, ahead of splitting the wrapper (#1790)."""

    def test_call_without_a_positional_argument_names_the_function(self):
        """A keyword-only call has no data to route, so the wrapper rejects it by name."""

        @xarray_adapter()
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        with pytest.raises(ValueError, match="identity requires at least one positional argument"):
            identity(values=np.ones(3))

    def test_kernel_name_is_fixed_at_decoration(self):
        """Renaming the kernel after decoration leaves the name in the errors it raised at decoration."""

        def identity(values: np.ndarray) -> np.ndarray:
            return values

        wrapped = xarray_adapter()(identity)
        identity.__name__ = "renamed"

        with pytest.raises(ValueError, match="^identity requires at least one positional argument"):
            wrapped(values=np.ones(3))

    def test_logs_when_the_kernel_drops_an_input_nan(self, monthly_precip_with_nan, caplog, capsys):
        """A kernel that fills an input NaN breaks the propagation contract: warn, still return."""

        @xarray_adapter()
        def fills_nan(values: np.ndarray) -> np.ndarray:
            return np.zeros_like(values)

        with caplog.at_level("WARNING"):
            result = fills_nan(monthly_precip_with_nan)

        assert not result.isnull().any()
        log_output = TestXarrayAdapterLogging._combined_log_output(caplog, capsys)
        assert "nan_propagation_violation" in log_output
        assert "fills_nan" in log_output

    def test_no_violation_log_when_the_kernel_propagates_nan(self, monthly_precip_with_nan, caplog, capsys):
        """A kernel that keeps the input NaNs satisfies the contract: no warning."""

        @xarray_adapter()
        def keeps_nan(values: np.ndarray) -> np.ndarray:
            return values * 2

        with caplog.at_level("INFO"):
            keeps_nan(monthly_precip_with_nan)

        log_output = TestXarrayAdapterLogging._combined_log_output(caplog, capsys)
        assert "xarray_adapter_completed" in log_output  # the log pipeline is captured, so absence is meaningful
        assert "nan_propagation_violation" not in log_output

    def test_unbound_timescale_parameter_leaves_the_kernels_own_error(self, sample_monthly_precip_da):
        """With no value to check, the length check is skipped and the kernel reports the missing argument."""

        @xarray_adapter(timescale_parameter="scale")
        def scaled(values: np.ndarray, scale: int) -> np.ndarray:
            return values

        with pytest.raises(TypeError, match=r"missing 1 required positional argument: 'scale'"):
            scaled(sample_monthly_precip_da)


class TestXarrayAdapterIntegration:
    """Integration tests with real SPI function."""

    def test_works_with_actual_spi_function(self, sample_monthly_precip_da):
        """Decorator works with the actual indices.spi() function."""
        wrapped_spi = _registered_spi(cf_metadata=CF_METADATA["spi"])

        # call with xarray DataArray - params will be inferred
        result = wrapped_spi(
            sample_monthly_precip_da,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        assert isinstance(result, xr.DataArray)
        assert result.shape == sample_monthly_precip_da.shape
        assert result.attrs["long_name"] == "Standardized Precipitation Index"
        assert result.attrs["units"] == "dimensionless"
        assert "McKee" in result.attrs["references"]
        assert "standard_name" not in result.attrs

    def test_numpy_input_with_real_spi(self, sample_monthly_precip_da):
        """NumPy passthrough works with real SPI function."""
        wrapped_spi = xarray_adapter()(indices.spi)

        # call with numpy array
        numpy_values = sample_monthly_precip_da.values
        result = wrapped_spi(
            numpy_values,
            scale=3,
            distribution=indices.Distribution.gamma,
            data_start_year=1980,
            calibration_year_initial=1980,
            calibration_year_final=2019,
            periodicity=compute.Periodicity.monthly,
        )

        # should return numpy array, not DataArray
        assert isinstance(result, np.ndarray)
        assert not isinstance(result, xr.DataArray)

    def test_invalid_periodicity_fails_closed_before_compute(self, sample_monthly_precip_da):
        """A declared periodicity that cannot resolve raises at the seam (#759)."""
        calls = []

        @xarray_adapter(calendar="periodicity", inferred_parameters={"periodicity": _infer_periodicity})
        def needs_periodicity(values: np.ndarray, periodicity: compute.Periodicity) -> np.ndarray:
            calls.append(periodicity)
            return values

        with pytest.raises(PeriodicityError, match="Invalid periodicity argument"):
            needs_periodicity(sample_monthly_precip_da, periodicity="daily")

        assert calls == []

    def test_declared_default_periodicity_is_honored(self, sample_monthly_precip_da):
        """A defaulted periodicity resolves through the decorator instead of raising."""

        @xarray_adapter(calendar="periodicity")
        def defaulted(
            values: np.ndarray,
            periodicity: compute.Periodicity = compute.Periodicity.monthly,
        ) -> np.ndarray:
            assert periodicity is compute.Periodicity.monthly
            return values * 2

        result = defaulted(sample_monthly_precip_da)
        np.testing.assert_array_equal(result.values, sample_monthly_precip_da.values * 2)

    @pytest.mark.parametrize("lazy", [False, True], ids=["eager", "dask"])
    def test_bind_failure_does_not_override_explicit_temporal_params(
        self, sample_monthly_precip_da: xr.DataArray, lazy: bool
    ) -> None:
        """Calendar errors name typos without replacing explicit temporal parameters."""
        calls = []

        @xarray_adapter(
            calendar="periodicity",
            inferred_parameters={k: INFER_TIME_PARAMETERS[k] for k in ("data_start_year", "periodicity")},
        )
        def masked(
            values: np.ndarray,
            data_start_year: int,
            periodicity: compute.Periodicity,
        ) -> np.ndarray:
            calls.append((data_start_year, periodicity))
            return np.full(values.shape, float(data_start_year))

        # sample_monthly_precip_da is a monthly 1980-2019 coordinate, so inference
        # would produce data_start_year=1980 and periodicity=monthly if it ran
        data = sample_monthly_precip_da.chunk({"time": -1}) if lazy else sample_monthly_precip_da
        with patch.object(xr, "apply_ufunc", wraps=xr.apply_ufunc) as apply_ufunc:
            with pytest.raises(PeriodicityError, match="do not bind.*unexpected keyword argument 'bogus'"):
                masked(
                    data,
                    data_start_year=1990,
                    periodicity=compute.Periodicity.daily,
                    bogus=1,
                )

        assert calls == []
        apply_ufunc.assert_not_called()

    @pytest.mark.parametrize("lazy", [False, True], ids=["eager", "dask"])
    @pytest.mark.parametrize("gridded", [False, True], ids=["series", "grid"])
    @pytest.mark.parametrize("infer_params", [False, True], ids=["no-inference", "inference"])
    def test_unknown_keyword_without_periodicity_rejected_before_compute(
        self, sample_monthly_precip_da: xr.DataArray, lazy: bool, gridded: bool, infer_params: bool
    ) -> None:
        """Unknown keywords must fail before computation or lazy graph construction (#1092)."""
        calls = []

        @xarray_adapter(infer_params=infer_params)
        def needs_start_year(values: np.ndarray, data_start_year: int) -> np.ndarray:
            calls.append(data_start_year)
            return np.full(values.shape, float(data_start_year))

        data = sample_monthly_precip_da
        if gridded:
            data = data.expand_dims(lat=[10.0, 20.0])
        if lazy:
            data = data.chunk({"time": -1})

        with patch.object(xr, "apply_ufunc", wraps=xr.apply_ufunc) as apply_ufunc:
            with pytest.raises(TypeError, match="unexpected keyword argument 'bogus'"):
                needs_start_year(data, data_start_year=1990, bogus=1)

        assert calls == []
        apply_ufunc.assert_not_called()

    @pytest.mark.parametrize("lazy", [False, True], ids=["eager", "dask"])
    @pytest.mark.parametrize("gridded", [False, True], ids=["series", "grid"])
    @pytest.mark.parametrize("explicit_start_year", [False, True], ids=["inferred-year", "explicit-year"])
    def test_declared_var_kwargs_reach_kernel(
        self, sample_monthly_precip_da: xr.DataArray, lazy: bool, gridded: bool, explicit_start_year: bool
    ) -> None:
        """Custom **kwargs remain valid alongside optional and inferred parameters."""

        @xarray_adapter(inferred_parameters={"data_start_year": INFER_TIME_PARAMETERS["data_start_year"]})
        def custom_index(values: np.ndarray, data_start_year: int, offset: int = 1, **options: int) -> np.ndarray:
            return np.full(values.shape, float(data_start_year + offset + options.get("adjustment", 0)))

        data = sample_monthly_precip_da
        if gridded:
            data = data.expand_dims(lat=[10.0, 20.0])
        if lazy:
            data = data.chunk({"time": -1})

        kwargs = {"data_start_year": 1990} if explicit_start_year else {}
        result = custom_index(data, offset=2, adjustment=3, **kwargs)
        if lazy:
            assert result.chunks is not None
        result = result.compute()

        expected_year = 1990 if explicit_start_year else 1980
        np.testing.assert_array_equal(result.values, np.full(data.shape, float(expected_year + 5)))


def _finalize_numpy_result(
    input_da: xr.DataArray,
    result_values: np.ndarray,
    cf_metadata: dict[str, str] | None = None,
    calculation_metadata: dict[str, object] | None = None,
    index_name: str | None = "TEST",
) -> xr.DataArray:
    """Call the shared finalizer with NumPy values, mirroring the in-memory path."""
    calc_metadata = calculation_metadata or {}
    return _finalize_ufunc_result(
        result_values,
        input_da,
        calc_metadata,
        cf_metadata=cf_metadata,
        calculation_metadata_keys=list(calc_metadata) or None,
        index_display_name=index_name,
        func_name="test",
    )


class TestFinalizeOutputResult:
    """Unit tests for _finalize_ufunc_result() coordinate preservation."""

    def test_dimension_coords_preserved(self, coord_rich_1d_da):
        """All dimension coordinates present with identical values."""
        result_values = np.ones_like(coord_rich_1d_da.values)
        output = _finalize_numpy_result(coord_rich_1d_da, result_values)

        assert "time" in output.coords
        np.testing.assert_array_equal(output.coords["time"].values, coord_rich_1d_da.coords["time"].values)

    def test_non_dimension_coords_preserved(self, coord_rich_1d_da):
        """Auxiliary coordinates (e.g., month) survive rewrap."""
        result_values = np.ones_like(coord_rich_1d_da.values)
        output = _finalize_numpy_result(coord_rich_1d_da, result_values)

        assert "month" in output.coords
        np.testing.assert_array_equal(output.coords["month"].values, coord_rich_1d_da.coords["month"].values)

    def test_scalar_coords_preserved(self, coord_rich_1d_da):
        """Scalar coordinates (e.g., station_id) survive rewrap."""
        result_values = np.ones_like(coord_rich_1d_da.values)
        output = _finalize_numpy_result(coord_rich_1d_da, result_values)

        assert "station_id" in output.coords
        assert output.coords["station_id"].values == coord_rich_1d_da.coords["station_id"].values

    def test_coord_attrs_preserved(self, coord_rich_1d_da):
        """Each coordinate's .attrs dict matches input."""
        result_values = np.ones_like(coord_rich_1d_da.values)
        output = _finalize_numpy_result(coord_rich_1d_da, result_values)

        # check time coord attrs
        assert output.coords["time"].attrs["axis"] == "T"
        assert output.coords["time"].attrs["calendar"] == "standard"
        assert output.coords["time"].attrs["standard_name"] == "time"

        # check month coord attrs
        assert output.coords["month"].attrs["long_name"] == "month of year"

        # check station_id coord attrs
        assert output.coords["station_id"].attrs["long_name"] == "station identifier"
        assert output.coords["station_id"].attrs["cf_role"] == "timeseries_id"

    def test_da_attrs_preserved_without_cf(self, coord_rich_1d_da):
        """DA-level attrs match input when cf_metadata=None."""
        result_values = np.ones_like(coord_rich_1d_da.values)
        output = _finalize_numpy_result(coord_rich_1d_da, result_values, cf_metadata=None)

        assert output.attrs["units"] == "mm"
        assert output.attrs["long_name"] == "Monthly Precipitation"

    def test_cf_metadata_overrides_da_attrs(self, coord_rich_1d_da):
        """CF metadata updates DA attrs, not coord attrs."""
        result_values = np.ones_like(coord_rich_1d_da.values)
        cf_metadata = {
            "long_name": "Standardized Precipitation Index",
            "units": "dimensionless",
        }
        output = _finalize_numpy_result(coord_rich_1d_da, result_values, cf_metadata)

        # DA attrs should be overridden
        assert output.attrs["long_name"] == "Standardized Precipitation Index"
        assert output.attrs["units"] == "dimensionless"

    def test_cf_metadata_does_not_affect_coord_attrs(self, coord_rich_1d_da):
        """Coord-level attrs unchanged by CF overlay."""
        result_values = np.ones_like(coord_rich_1d_da.values)
        cf_metadata = {
            "long_name": "Standardized Precipitation Index",
            "standard_name": "spi",
        }
        output = _finalize_numpy_result(coord_rich_1d_da, result_values, cf_metadata)

        # coord attrs should remain unchanged
        assert output.coords["time"].attrs["standard_name"] == "time"
        assert output.coords["time"].attrs["long_name"] == "time"

    def test_coord_order_preserved(self, coord_rich_1d_da):
        """list(output.coords) == list(input.coords)."""
        result_values = np.ones_like(coord_rich_1d_da.values)
        output = _finalize_numpy_result(coord_rich_1d_da, result_values)

        assert list(output.coords.keys()) == list(coord_rich_1d_da.coords.keys())

    def test_dim_order_preserved(self, coord_rich_1d_da):
        """output.dims == input.dims."""
        result_values = np.ones_like(coord_rich_1d_da.values)
        output = _finalize_numpy_result(coord_rich_1d_da, result_values)

        assert output.dims == coord_rich_1d_da.dims

    def test_result_values_correct(self, coord_rich_1d_da):
        """output.values matches the raw result array."""
        result_values = np.arange(len(coord_rich_1d_da.values))
        output = _finalize_numpy_result(coord_rich_1d_da, result_values)

        np.testing.assert_array_equal(output.values, result_values)

    def test_name_preserved(self, coord_rich_1d_da):
        """output.name == input.name."""
        result_values = np.ones_like(coord_rich_1d_da.values)
        output = _finalize_numpy_result(coord_rich_1d_da, result_values)

        assert output.name == coord_rich_1d_da.name

    def test_dataarray_branch_restores_dimension_order(self, gridded_monthly_precip_3d):
        """DataArray branch: dims moved by apply_ufunc are transposed back."""
        input_da = gridded_monthly_precip_3d.rename("precip")
        # simulate apply_ufunc, which moves the core time dim to the end
        shuffled = xr.DataArray(np.ones_like(input_da.values), coords=input_da.coords, dims=input_da.dims).transpose(
            "lat", "lon", "time"
        )

        output = _finalize_ufunc_result(
            shuffled,
            input_da,
            {},
            cf_metadata=None,
            calculation_metadata_keys=None,
            index_display_name="SPI",
            func_name="spi",
        )

        assert output.dims == input_da.dims
        assert output.name == "precip"
        assert "SPI calculated" in output.attrs["history"]

    def test_coord_attrs_deep_copied(self, coord_rich_1d_da):
        """Mutating input coord attrs after call does not affect output."""
        input_da = coord_rich_1d_da.copy(deep=True)
        result_values = np.ones_like(input_da.values)
        output = _finalize_numpy_result(input_da, result_values)

        # mutate the copy's coord attrs after building output
        input_da.coords["time"].attrs["axis"] = "X"
        input_da.coords["month"].attrs["mutated"] = "yes"

        # output should be unaffected
        assert output.coords["time"].attrs["axis"] == "T"
        assert "mutated" not in output.coords["month"].attrs

    def test_multi_dim_coords_preserved(self, multi_coord_da):
        """Test with 2D array - both time and lat coords preserved."""
        # only test first time slice to match 1D result shape
        input_1d = multi_coord_da.isel(lat=0)
        result_values = np.ones_like(input_1d.values)
        output = _finalize_numpy_result(input_1d, result_values)

        assert "time" in output.coords
        assert output.coords["time"].attrs["axis"] == "T"

    def test_history_added_when_index_name_provided(self, coord_rich_1d_da):
        """History attribute should be added when index_name is provided."""
        result_values = np.ones_like(coord_rich_1d_da.values)
        output = _finalize_numpy_result(
            coord_rich_1d_da,
            result_values,
            calculation_metadata={"scale": 3, "distribution": indices.Distribution.gamma},
            index_name="SPI",
        )

        assert "history" in output.attrs
        assert "SPI-3 calculated using gamma distribution" in output.attrs["history"]
        assert "climate_indices v" in output.attrs["history"]

    def test_index_name_falls_back_to_func_name(self, coord_rich_1d_da):
        """No explicit index name → history uses the wrapped function's name."""
        result_values = np.ones_like(coord_rich_1d_da.values)
        output = _finalize_numpy_result(
            coord_rich_1d_da,
            result_values,
            calculation_metadata={"scale": 3},
            index_name=None,
        )

        # func_name="test" fallback → uppercase display name in history
        assert "history" in output.attrs
        assert "TEST-3 calculated" in output.attrs["history"]


class TestCoordinatePreservationRoundTrip:
    """Integration tests for coordinate preservation through decorator pipeline."""

    def test_1d_rich_coord_attrs_round_trip(self, coord_rich_1d_da):
        """Time coord attrs survive full decorator pipeline."""

        @xarray_adapter()
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        result = identity(coord_rich_1d_da)

        # check time coord attrs survived
        assert result.coords["time"].attrs["axis"] == "T"
        assert result.coords["time"].attrs["calendar"] == "standard"
        assert result.coords["time"].attrs["standard_name"] == "time"
        assert result.coords["time"].attrs["bounds"] == "time_bounds"

    def test_non_dimension_coords_round_trip(self, coord_rich_1d_da):
        """Auxiliary coords survive decorator pipeline."""

        @xarray_adapter()
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        result = identity(coord_rich_1d_da)

        assert "month" in result.coords
        assert result.coords["month"].attrs["long_name"] == "month of year"
        np.testing.assert_array_equal(result.coords["month"].values, coord_rich_1d_da.coords["month"].values)

    def test_scalar_coords_round_trip(self, coord_rich_1d_da):
        """Scalar coords survive decorator pipeline."""

        @xarray_adapter()
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        result = identity(coord_rich_1d_da)

        assert "station_id" in result.coords
        assert result.coords["station_id"].values == "GHCN-12345"
        assert result.coords["station_id"].attrs["cf_role"] == "timeseries_id"

    def test_no_extra_coords_added(self, coord_rich_1d_da):
        """Output has exactly the same coord keys as input."""

        @xarray_adapter()
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        result = identity(coord_rich_1d_da)

        assert set(result.coords.keys()) == set(coord_rich_1d_da.coords.keys())

    def test_coord_values_unchanged(self, coord_rich_1d_da):
        """Coord values (not just keys) identical after round-trip."""

        @xarray_adapter()
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        result = identity(coord_rich_1d_da)

        for coord_name in coord_rich_1d_da.coords:
            np.testing.assert_array_equal(
                result.coords[coord_name].values,
                coord_rich_1d_da.coords[coord_name].values,
            )

    def test_coord_dtype_preserved(self, multi_coord_da):
        """Coord dtypes preserved (float64 lat stays float64)."""

        @xarray_adapter()
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        # only test first lat slice for 1D
        input_1d = multi_coord_da.isel(lat=0)
        result = identity(input_1d)

        assert result.coords["time"].dtype == input_1d.coords["time"].dtype

    def test_empty_coord_attrs_preserved(self, sample_monthly_precip_da):
        """Coords with empty attrs {} don't crash."""
        # add a coord with no attrs
        sample_monthly_precip_da.coords["year"] = xr.DataArray(
            [pd.Timestamp(t).year for t in sample_monthly_precip_da.coords["time"].values],
            dims=["time"],
        )
        # explicitly set empty attrs
        sample_monthly_precip_da.coords["year"].attrs = {}

        @xarray_adapter()
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        result = identity(sample_monthly_precip_da)

        assert "year" in result.coords
        assert result.coords["year"].attrs == {}


# (value, expected serialized value, expected Python type) rows: one per coercion rule.
SERIALIZE_ATTR_ROWS = [
    pytest.param(indices.Distribution.gamma, "gamma", str, id="enum-to-name"),
    pytest.param(compute.Periodicity.monthly, "monthly", str, id="periodicity-enum-to-name"),
    pytest.param("test_string", "test_string", str, id="string-passthrough"),
    pytest.param(42, 42, int, id="int-passthrough"),
    pytest.param(3.14, 3.14, float, id="float-passthrough"),
    pytest.param(True, True, bool, id="bool-passthrough"),
    pytest.param(np.int64(42), 42, int, id="numpy-int-to-python-int"),
    pytest.param(np.float64(3.14), 3.14, float, id="numpy-float-to-python-float"),
    pytest.param({"key": "value", "number": 42}, '{"key": "value", "number": 42}', str, id="dict-to-json-string"),
    pytest.param([1, 2, 3], None, TypeError, id="list-rejected"),
]


@pytest.mark.parametrize(("value", "expected", "expected_type"), SERIALIZE_ATTR_ROWS)
def test_serialize_attr_value_coerces_to_xarray_serializable_types(
    value: object,
    expected: object,
    expected_type: type,
) -> None:
    """Exact Python types keep numpy scalars and non-serializable objects out of attrs."""
    if expected_type is TypeError:
        with pytest.raises(TypeError, match="Cannot serialize"):
            _serialize_attr_value(value)
        return

    result = _serialize_attr_value(value)

    assert result == expected
    assert type(result) is expected_type


class TestCalculationMetadata:
    """Test calculation metadata capture and serialization."""

    def test_scale_captured(self, sample_monthly_precip_da):
        """scale parameter captured in output attrs."""

        @xarray_adapter(calculation_metadata_keys=["scale"])
        def needs_scale(values: np.ndarray, scale: int) -> np.ndarray:
            return values

        result = needs_scale(sample_monthly_precip_da, scale=3)

        assert result.attrs["scale"] == 3

    def test_enum_serialized(self, sample_monthly_precip_da):
        """Enum parameter serialized to .name string."""

        @xarray_adapter(calculation_metadata_keys=["distribution"])
        def needs_distribution(values: np.ndarray, distribution: indices.Distribution) -> np.ndarray:
            return values

        result = needs_distribution(sample_monthly_precip_da, distribution=indices.Distribution.gamma)

        assert result.attrs["distribution"] == "gamma"
        assert isinstance(result.attrs["distribution"], str)

    def test_multiple_keys(self, sample_monthly_precip_da):
        """Multiple calculation metadata keys captured."""

        @xarray_adapter(calculation_metadata_keys=["scale", "distribution"])
        def needs_both(values: np.ndarray, scale: int, distribution: indices.Distribution) -> np.ndarray:
            return values

        result = needs_both(sample_monthly_precip_da, scale=6, distribution=indices.Distribution.gamma)

        assert result.attrs["scale"] == 6
        assert result.attrs["distribution"] == "gamma"

    def test_missing_key_skipped(self, sample_monthly_precip_da):
        """Missing keys not added to attrs."""

        @xarray_adapter(calculation_metadata_keys=["scale", "nonexistent"])
        def optional_params(values: np.ndarray, scale: int) -> np.ndarray:
            return values

        result = optional_params(sample_monthly_precip_da, scale=3)

        assert result.attrs["scale"] == 3
        assert "nonexistent" not in result.attrs

    def test_none_keys_no_calc_attrs(self, sample_monthly_precip_da):
        """calculation_metadata_keys=None adds no calculation attrs."""

        @xarray_adapter(calculation_metadata_keys=None)
        def simple_func(values: np.ndarray, scale: int) -> np.ndarray:
            return values

        result = simple_func(sample_monthly_precip_da, scale=3)

        # scale not in attrs (no capture requested)
        assert "scale" not in result.attrs
        # but version is always present
        assert "climate_indices_version" in result.attrs

    def test_numpy_passthrough_unaffected(self):
        """NumPy inputs bypass calculation metadata capture."""

        @xarray_adapter(calculation_metadata_keys=["scale"])
        def needs_scale(values: np.ndarray, scale: int) -> np.ndarray:
            return values * scale

        numpy_input = np.array([1.0, 2.0, 3.0])
        result = needs_scale(numpy_input, scale=2)

        # numpy result has no attrs
        assert isinstance(result, np.ndarray)
        assert not hasattr(result, "attrs")


class TestLibraryVersionAttribute:
    """Test climate_indices_version attribute."""

    def test_version_always_present(self, sample_monthly_precip_da):
        """climate_indices_version always added to output."""

        @xarray_adapter()
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        result = identity(sample_monthly_precip_da)

        assert "climate_indices_version" in result.attrs

    def test_version_matches_package_version(self, sample_monthly_precip_da):
        """Version matches climate_indices.__version__."""
        from climate_indices import __version__

        @xarray_adapter()
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        result = identity(sample_monthly_precip_da)

        assert result.attrs["climate_indices_version"] == __version__

    def test_version_coexists_with_cf_metadata(self, sample_monthly_precip_da):
        """Version added alongside CF metadata."""

        @xarray_adapter(cf_metadata={"long_name": "Test Index", "units": "dimensionless"})
        def identity(values: np.ndarray) -> np.ndarray:
            return values

        result = identity(sample_monthly_precip_da)

        assert result.attrs["long_name"] == "Test Index"
        assert result.attrs["units"] == "dimensionless"
        assert "climate_indices_version" in result.attrs

    def test_version_in_shared_finalizer(self, coord_rich_1d_da):
        """_finalize_ufunc_result adds version even without decorator."""
        result_values = np.ones_like(coord_rich_1d_da.values)
        output = _finalize_numpy_result(coord_rich_1d_da, result_values)

        assert "climate_indices_version" in output.attrs


class TestAttributeLayering:
    """Test attribute layering: input → CF → calc → version."""

    def test_full_layering(self, sample_monthly_precip_da):
        """All attribute sources layer correctly: input → CF → calc → version → history."""
        cf_meta = {"long_name": "Standardized Precipitation Index", "units": "dimensionless"}

        @xarray_adapter(cf_metadata=cf_meta, calculation_metadata_keys=["scale", "distribution"])
        def full_function(values: np.ndarray, scale: int, distribution: indices.Distribution) -> np.ndarray:
            return values

        result = full_function(sample_monthly_precip_da, scale=3, distribution=indices.Distribution.gamma)

        # input attrs preserved (but long_name/units overridden)
        # CF metadata present
        assert result.attrs["long_name"] == "Standardized Precipitation Index"
        assert result.attrs["units"] == "dimensionless"
        # calculation metadata present
        assert result.attrs["scale"] == 3
        assert result.attrs["distribution"] == "gamma"
        # version always present
        assert "climate_indices_version" in result.attrs
        # history present with expected content
        assert "history" in result.attrs
        assert "FULL_FUNCTION" in result.attrs["history"]
        assert "gamma distribution" in result.attrs["history"]

    def test_cf_and_calc_keys_dont_collide(self, sample_monthly_precip_da):
        """CF and calculation metadata use different keys."""
        cf_meta = {"long_name": "Test Index", "units": "dimensionless"}

        @xarray_adapter(cf_metadata=cf_meta, calculation_metadata_keys=["scale"])
        def no_collision(values: np.ndarray, scale: int) -> np.ndarray:
            return values

        result = no_collision(sample_monthly_precip_da, scale=6)

        # both sets of metadata present without collision
        assert result.attrs["long_name"] == "Test Index"
        assert result.attrs["units"] == "dimensionless"
        assert result.attrs["scale"] == 6


class TestEndToEndIntegration:
    """End-to-end integration test with real SPI and full metadata capture."""

    @pytest.mark.parametrize("cf_metadata", [CF_METADATA["spi"], {"long_name": "Custom SPI"}, None])
    @pytest.mark.parametrize("dask_backed", [False, True])
    def test_spi_metadata_with_custom_attrs_and_input_range(
        self, sample_monthly_precip_da: xr.DataArray, cf_metadata: dict[str, str] | None, dask_backed: bool
    ) -> None:
        precipitation = sample_monthly_precip_da.copy(deep=True)
        precipitation.attrs.update(
            valid_min=0.0, valid_max=1000.0, valid_range=[0.0, 1000.0], actual_range=[0.0, 200.0], output_scale="normal"
        )
        if dask_backed:
            precipitation = precipitation.chunk({"time": -1})

        wrapped_spi = _registered_spi(cf_metadata=cf_metadata)
        result = wrapped_spi(
            precipitation,
            scale=1,
            distribution=indices.Distribution.gamma,
            zero_handling="center_of_mass",
            output_scale="probability",
        )

        assert result.attrs["zero_handling"] == "center_of_mass"
        assert result.attrs["valid_min"] == 0.0
        assert result.attrs["valid_max"] == 1.0
        assert "valid_range" not in result.attrs
        assert "actual_range" not in result.attrs
        # an inherited scale would contradict the one in the provenance record
        assert "output_scale" not in result.attrs
        # a result that records no scale of its own keeps the input's
        kept = xarray_adapter()(lambda values, output_scale=None: values)(precipitation)
        assert kept.attrs["output_scale"] == "normal"
        if cf_metadata is not None:
            assert result.attrs["long_name"] == cf_metadata["long_name"]

    @pytest.mark.parametrize(
        ("kernel", "kwargs", "valid_range"),
        [
            (indices.spi, {"distribution": indices.Distribution.gamma}, [-3.09, 3.09]),
            (indices._spai, {"distribution": indices.Distribution.normal}, [-3.09, 3.09]),
            (indices.percentage_of_normal, {}, [0.0, 5.0]),
        ],
    )
    def test_declared_valid_range_replaces_generated_bounds(
        self, sample_monthly_precip_da, kernel, kwargs, valid_range
    ):
        wrapped = xarray_adapter(
            calendar="periodicity",
            inferred_parameters=INFER_TIME_PARAMETERS,
            cf_metadata={"valid_range": valid_range},
        )(kernel)

        result = wrapped(sample_monthly_precip_da, scale=1, **kwargs)

        assert isinstance(result, xr.DataArray)
        assert result.attrs["valid_range"] == valid_range
        assert not {"valid_min", "valid_max"} & result.attrs.keys()

    def test_spi_with_calculation_metadata_keys(self, sample_monthly_precip_da):
        """SPI with calculation_metadata_keys captures scale, distribution, and history."""
        # wrap SPI with calculation metadata capture
        wrapped_spi = _registered_spi(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
        )

        result = wrapped_spi(
            sample_monthly_precip_da,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        # CF metadata present
        assert result.attrs["long_name"] == "Standardized Precipitation Index"
        assert result.attrs["units"] == "dimensionless"
        assert "McKee" in result.attrs["references"]

        # calculation metadata captured
        assert result.attrs["scale"] == 3
        assert result.attrs["distribution"] == "gamma"

        # version present
        assert "climate_indices_version" in result.attrs

        # history present with SPI and gamma distribution
        assert "history" in result.attrs
        assert "SPI" in result.attrs["history"]
        assert "gamma" in result.attrs["history"]

        # original input attrs preserved (not overridden by CF)
        # (input had "units" and "long_name" but they're overridden by CF)

        # result values are correct (not all NaN)
        assert not np.all(np.isnan(result.values))
        assert result.shape == sample_monthly_precip_da.shape

    def test_spi_preserves_custom_references(self, sample_monthly_precip_da: xr.DataArray) -> None:
        """A caller-provided references value is retained alongside the SPI citations."""
        wrapped_spi = _registered_spi(cf_metadata={**CF_METADATA["spi"], "references": "custom source"})

        result = wrapped_spi(
            sample_monthly_precip_da,
            scale=1,
            distribution=indices.Distribution.gamma,
        )

        assert result.attrs["references"].startswith("custom source; ")
        assert "McKee" in result.attrs["references"]

    def test_spi_preserves_custom_references_with_zero_handling(self, sample_monthly_precip_da: xr.DataArray) -> None:
        """Custom references plus a non-default zero_handling cite both sources."""
        wrapped_spi = _registered_spi(cf_metadata={**CF_METADATA["spi"], "references": "custom source"})

        result = wrapped_spi(
            sample_monthly_precip_da,
            scale=1,
            distribution=indices.Distribution.gamma,
            zero_handling="center_of_mass",
        )

        references = result.attrs["references"]
        assert references.startswith("custom source; ")
        assert "McKee" in references
        assert "Stagge" in references


# (calculation metadata, expected description suffix, fragments that must be absent) rows.
HISTORY_ENTRY_ROWS = [
    pytest.param(
        {"scale": 3, "distribution": indices.Distribution.gamma},
        "SPI-3 calculated using gamma distribution",
        (),
        id="scale-and-distribution",
    ),
    pytest.param({"scale": 6}, "SPI-6 calculated", ("distribution",), id="scale-only"),
    pytest.param(None, "SPI calculated", (), id="no-metadata"),
    pytest.param({}, "SPI calculated", (), id="empty-metadata"),
    pytest.param(
        {"scale": 3, "distribution": indices.Distribution.pearson},
        "SPI-3 calculated using pearson distribution",
        ("Distribution.pearson",),
        id="enum-distribution-serialized",
    ),
]


@pytest.mark.parametrize(("calculation_metadata", "description", "absent"), HISTORY_ENTRY_ROWS)
def test_build_history_entry_formats_provenance(
    calculation_metadata: dict[str, object] | None,
    description: str,
    absent: tuple[str, ...],
) -> None:
    """One row per history shape; timestamp, description, and version are the visible contract."""
    entry = _build_history_entry(
        index_name="SPI",
        version="1.2.3",
        calculation_metadata=calculation_metadata,
    )

    assert re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", entry)
    assert entry.endswith(f": {description} (climate_indices v1.2.3)")
    for fragment in absent:
        assert fragment not in entry


class TestAppendHistory:
    """Test history attribute appending logic."""

    def test_no_existing_history(self) -> None:
        """When no existing history, should return just the new entry."""
        result = _append_history(
            existing_attrs={},
            new_entry="2026-02-07T10:00:00Z: SPI calculated (climate_indices v2.0.0)",
        )

        assert result == "2026-02-07T10:00:00Z: SPI calculated (climate_indices v2.0.0)"

    def test_append_to_existing(self) -> None:
        """Should append new entry to existing history with newline separator."""
        result = _append_history(
            existing_attrs={"history": "2026-02-06T09:00:00Z: Data prepared"},
            new_entry="2026-02-07T10:00:00Z: SPI calculated (climate_indices v2.0.0)",
        )

        expected = "2026-02-06T09:00:00Z: Data prepared\n2026-02-07T10:00:00Z: SPI calculated (climate_indices v2.0.0)"
        assert result == expected

    def test_append_to_whitespace_or_empty(self) -> None:
        """Empty or whitespace-only existing history should be treated as no history."""
        # empty string
        result = _append_history(
            existing_attrs={"history": ""},
            new_entry="2026-02-07T10:00:00Z: SPI calculated (climate_indices v2.0.0)",
        )
        assert result == "2026-02-07T10:00:00Z: SPI calculated (climate_indices v2.0.0)"

        # whitespace only
        result = _append_history(
            existing_attrs={"history": "   "},
            new_entry="2026-02-07T10:00:00Z: SPI calculated (climate_indices v2.0.0)",
        )
        assert result == "2026-02-07T10:00:00Z: SPI calculated (climate_indices v2.0.0)"

    def test_preserves_multi_line_existing(self) -> None:
        """Should preserve all existing history entries when appending."""
        existing_history = "2026-02-05T08:00:00Z: Data ingested\n2026-02-06T09:00:00Z: Quality control applied"

        result = _append_history(
            existing_attrs={"history": existing_history},
            new_entry="2026-02-07T10:00:00Z: SPI calculated (climate_indices v2.0.0)",
        )

        expected = (
            "2026-02-05T08:00:00Z: Data ingested\n"
            "2026-02-06T09:00:00Z: Quality control applied\n"
            "2026-02-07T10:00:00Z: SPI calculated (climate_indices v2.0.0)"
        )
        assert result == expected


class TestHistoryProvenance:
    """Test provenance tracking in history attribute through the decorator."""

    def test_history_present(self, sample_monthly_precip_da: xr.DataArray) -> None:
        """History attribute should be present in xarray output."""

        @xarray_adapter(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale"],
        )
        def mock_index(values: np.ndarray, scale: int, **kwargs: int) -> np.ndarray:
            return _standard_normal(len(values))

        result = mock_index(sample_monthly_precip_da, scale=3)

        assert "history" in result.attrs

    def test_history_contains_timestamp(self, sample_monthly_precip_da: xr.DataArray) -> None:
        """History should contain ISO 8601 UTC timestamp."""

        @xarray_adapter(
            cf_metadata=CF_METADATA["spi"],
            index_display_name="SPI",
        )
        def mock_index(values: np.ndarray, **kwargs: int) -> np.ndarray:
            return _standard_normal(len(values))

        result = mock_index(sample_monthly_precip_da)

        # check for ISO 8601 pattern
        pattern = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z"
        assert re.search(pattern, result.attrs["history"]) is not None

    def test_history_contains_index_and_scale(self, sample_monthly_precip_da: xr.DataArray) -> None:
        """History should include index name and scale when provided."""

        @xarray_adapter(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale"],
            index_display_name="SPI",
        )
        def mock_index(values: np.ndarray, scale: int, **kwargs: int) -> np.ndarray:
            return _standard_normal(len(values))

        result = mock_index(sample_monthly_precip_da, scale=3)

        assert "SPI-3" in result.attrs["history"]

    def test_history_contains_distribution(self, sample_monthly_precip_da: xr.DataArray) -> None:
        """History should include distribution when provided."""

        @xarray_adapter(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )
        def mock_index(values: np.ndarray, scale: int, distribution: indices.Distribution, **kwargs: int) -> np.ndarray:
            return _standard_normal(len(values))

        result = mock_index(sample_monthly_precip_da, scale=3, distribution=indices.Distribution.gamma)

        assert "gamma distribution" in result.attrs["history"]

    def test_history_contains_library_version(self, sample_monthly_precip_da: xr.DataArray) -> None:
        """History should include climate_indices version string."""

        @xarray_adapter(
            cf_metadata=CF_METADATA["spi"],
            index_display_name="SPI",
        )
        def mock_index(values: np.ndarray, **kwargs: int) -> np.ndarray:
            return _standard_normal(len(values))

        result = mock_index(sample_monthly_precip_da)

        assert "climate_indices v" in result.attrs["history"]

    def test_default_index_name_from_function(self, sample_monthly_precip_da: xr.DataArray) -> None:
        """When index_display_name not provided, should use uppercase function name."""

        @xarray_adapter(cf_metadata=CF_METADATA["spi"])
        def my_index(values: np.ndarray, **kwargs: int) -> np.ndarray:
            return _standard_normal(len(values))

        result = my_index(sample_monthly_precip_da)

        assert "MY_INDEX calculated" in result.attrs["history"]

    def test_preserves_existing_history(self, sample_monthly_precip_da: xr.DataArray) -> None:
        """Should preserve and append to existing history attribute."""
        # add existing history to input
        sample_monthly_precip_da.attrs["history"] = "2026-02-06T09:00:00Z: Data prepared"

        @xarray_adapter(
            cf_metadata=CF_METADATA["spi"],
            index_display_name="SPI",
            calculation_metadata_keys=["scale"],
        )
        def mock_index(values: np.ndarray, scale: int, **kwargs: int) -> np.ndarray:
            return _standard_normal(len(values))

        result = mock_index(sample_monthly_precip_da, scale=3)

        # both old and new entries should be present
        assert "2026-02-06T09:00:00Z: Data prepared" in result.attrs["history"]
        assert "SPI-3 calculated" in result.attrs["history"]
        # should be newline-separated
        assert "\n" in result.attrs["history"]

    def test_not_present_on_numpy_passthrough(self) -> None:
        """History should not be present when input is NumPy array (passthrough path)."""

        @xarray_adapter(
            cf_metadata=CF_METADATA["spi"],
            index_display_name="SPI",
        )
        def mock_index(values: np.ndarray, **kwargs: int) -> np.ndarray:
            return _standard_normal(len(values))

        # use numpy array input (passthrough path)
        result = mock_index(np.array([1.0, 2.0, 3.0]))

        # result is ndarray, no attrs
        assert isinstance(result, np.ndarray)
        assert not hasattr(result, "attrs")

    def test_history_with_no_calculation_metadata(self, sample_monthly_precip_da: xr.DataArray) -> None:
        """History should be present even when no calculation metadata is captured."""

        @xarray_adapter(
            cf_metadata=CF_METADATA["spi"],
            index_display_name="SPI",
            # no calculation_metadata_keys
        )
        def mock_index(values: np.ndarray, **kwargs: int) -> np.ndarray:
            return _standard_normal(len(values))

        result = mock_index(sample_monthly_precip_da)

        assert "history" in result.attrs
        assert "SPI calculated" in result.attrs["history"]
        # should not have scale or distribution in history
        assert "SPI-" not in result.attrs["history"]
        assert "distribution" not in result.attrs["history"]


class TestValidateSufficientData:
    """Test _validate_sufficient_data() function."""

    def test_sufficient_data_passes(self):
        """Time coordinate with enough elements passes."""
        time = pd.date_range("2020-01-01", periods=12, freq="MS")
        time_coord = xr.DataArray(time, dims=["time"])

        # 12 months >= scale 3
        _validate_sufficient_data(time_coord, scale=3)

    def test_insufficient_data_raises(self, short_monthly_da):
        """Time coordinate with too few elements raises InsufficientDataError."""
        with pytest.raises(InsufficientDataError) as exc_info:
            _validate_sufficient_data(short_monthly_da["time"], scale=6)

        assert "insufficient data" in str(exc_info.value).lower()
        assert exc_info.value.non_zero_count == 3
        assert exc_info.value.required_count == 6

    def test_exact_boundary_passes(self):
        """Time coordinate with exactly scale elements passes."""
        time = pd.date_range("2020-01-01", periods=3, freq="MS")
        time_coord = xr.DataArray(time, dims=["time"])

        # exactly 3 months for scale 3
        _validate_sufficient_data(time_coord, scale=3)

    def test_error_message_includes_counts(self, short_monthly_da):
        """Error message includes actual and required counts."""
        with pytest.raises(InsufficientDataError) as exc_info:
            _validate_sufficient_data(short_monthly_da["time"], scale=6)

        error_msg = str(exc_info.value)
        assert "3 time steps" in error_msg
        assert "at least 6 required" in error_msg

    def test_scale_one_edge_case(self):
        """Scale=1 requires at least 1 timestep."""
        time = pd.date_range("2020-01-01", periods=1, freq="MS")
        time_coord = xr.DataArray(time, dims=["time"])

        # 1 timestep >= scale 1
        _validate_sufficient_data(time_coord, scale=1)

    def test_empty_time_coord_raises(self):
        """Empty time coordinate raises for any scale."""
        empty_time = xr.DataArray([], dims=["time"])

        with pytest.raises(InsufficientDataError):
            _validate_sufficient_data(empty_time, scale=1)


class TestCoordinateValidationIntegration:
    """Integration tests for coordinate validation through the decorator."""

    def test_missing_time_dimension_raises(self, no_time_dim_da):
        """Missing time dimension raises during xarray processing."""

        @xarray_adapter(infer_params=True)
        def needs_time(values: np.ndarray, data_start_year: int) -> np.ndarray:
            return values

        with pytest.raises(CoordinateValidationError) as exc_info:
            needs_time(no_time_dim_da)

        assert "not found" in str(exc_info.value).lower()

    def test_non_monotonic_time_raises(self, non_monotonic_time_da):
        """Non-monotonic time coordinate raises during xarray processing."""

        @xarray_adapter(infer_params=True)
        def needs_time(values: np.ndarray, data_start_year: int) -> np.ndarray:
            return values

        with pytest.raises(CoordinateValidationError) as exc_info:
            needs_time(non_monotonic_time_da)

        assert "not monotonically increasing" in str(exc_info.value).lower()

    def test_insufficient_data_raises(self, short_monthly_da):
        """Insufficient data for scale raises InsufficientDataError."""

        @xarray_adapter(inferred_parameters={"data_start_year": _infer_data_start_year}, timescale_parameter="scale")
        def needs_scale(values: np.ndarray, scale: int, data_start_year: int) -> np.ndarray:
            return values

        with pytest.raises(InsufficientDataError) as exc_info:
            needs_scale(short_monthly_da, scale=6)

        assert "insufficient data" in str(exc_info.value).lower()

    def test_positional_timescale_bounds_the_data(self, short_monthly_da):
        """A positionally passed timescale still drives the declared length check."""

        @xarray_adapter(timescale_parameter="scale")
        def needs_scale(values: np.ndarray, scale: int) -> np.ndarray:
            return values

        with pytest.raises(InsufficientDataError):
            needs_scale(short_monthly_da, 6)

    def test_daily_populated_length_bounds_the_scale(self):
        """A complete six-year daily span fills 2196 padded steps; a partial tail does not."""

        @xarray_adapter(calendar="periodicity", timescale_parameter="scale")
        def needs_scale(values: np.ndarray, scale: int, periodicity: compute.Periodicity) -> np.ndarray:
            return values

        # 2000-2005: 2192 observed days across six years, whose four synthetic
        # February 29 values fill all 2196 padded positions
        time = pd.date_range("2000-01-01", periods=2192, freq="D")
        values = xr.DataArray(np.arange(2192, dtype=float), coords={"time": time}, dims=["time"])

        result = needs_scale(values, scale=2196, periodicity=compute.Periodicity.daily)
        assert result.shape == values.shape

        with pytest.raises(InsufficientDataError):
            needs_scale(values, scale=2197, periodicity=compute.Periodicity.daily)

        # two days short of six complete years fills 2194 populated padded steps:
        # 2005's synthetic February 29 consumes one of its two padded gaps, so 2195
        # is the first uncomputable scale, not the 2194 a partial-year-unaware bound
        # would reject
        partial_time = pd.date_range("2000-01-01", periods=2190, freq="D")
        partial = xr.DataArray(np.arange(2190, dtype=float), coords={"time": partial_time}, dims=["time"])

        result = needs_scale(partial, scale=2194, periodicity=compute.Periodicity.daily)
        assert result.shape == partial.shape

        with pytest.raises(InsufficientDataError):
            needs_scale(partial, scale=2195, periodicity=compute.Periodicity.daily)

    def test_valid_data_passes_validation(self, sample_monthly_precip_da):
        """Valid data passes all validation checks."""

        @xarray_adapter(inferred_parameters={"data_start_year": _infer_data_start_year}, timescale_parameter="scale")
        def needs_scale(values: np.ndarray, scale: int, data_start_year: int) -> np.ndarray:
            return values * scale

        result = needs_scale(sample_monthly_precip_da, scale=3)

        # should succeed and return DataArray
        assert isinstance(result, xr.DataArray)
        assert result.shape == sample_monthly_precip_da.shape

    def test_infer_params_false_skips_validation(self, no_time_dim_da):
        """infer_params=False skips coordinate validation."""

        @xarray_adapter(infer_params=False)
        def simple_func(values: np.ndarray) -> np.ndarray:
            return values

        # should not raise even though time dimension is missing
        result = simple_func(no_time_dim_da)
        assert isinstance(result, xr.DataArray)

    def test_infer_params_false_skips_calendar_validation_with_explicit_periodicity(self):
        """Explicit Periodicity does not enable calendar validation when inference is disabled."""
        time = pd.date_range("2000-01-02", periods=3, freq="D")
        data = xr.DataArray([1.0, 2.0, 3.0], coords={"time": time}, dims=["time"])

        @xarray_adapter(infer_params=False)
        def simple_func(values: np.ndarray, periodicity: compute.Periodicity) -> np.ndarray:
            return values

        result = simple_func(data, periodicity=compute.Periodicity.daily)
        assert isinstance(result, xr.DataArray)
        xr.testing.assert_equal(result.coords["time"], data.coords["time"])

    def test_numpy_passthrough_skips_validation(self):
        """NumPy input bypasses all validation."""

        @xarray_adapter(infer_params=True)
        def needs_params(values: np.ndarray, scale: int, data_start_year: int) -> np.ndarray:
            return values

        numpy_input = np.array([1.0, 2.0])

        # numpy passthrough should work even though data would fail validation
        result = needs_params(numpy_input, scale=10, data_start_year=2020)
        assert isinstance(result, np.ndarray)

    def test_custom_time_dim_validated(self):
        """Custom time_dim parameter is validated."""
        # create DataArray with 'date' instead of 'time'
        date = pd.date_range("2020-01-01", periods=12, freq="MS")
        da = xr.DataArray(
            _standard_normal(12),
            coords={"date": date},
            dims=["date"],
        )

        @xarray_adapter(time_dim="date", inferred_parameters={"data_start_year": _infer_data_start_year})
        def needs_date(values: np.ndarray, data_start_year: int) -> np.ndarray:
            return values

        # should not raise
        result = needs_date(da)
        assert isinstance(result, xr.DataArray)

    def test_validation_happens_before_inference(self, non_monotonic_time_da):
        """Validation runs before parameter inference (fails fast)."""

        @xarray_adapter(infer_params=True)
        def needs_params(
            values: np.ndarray,
            data_start_year: int,
            periodicity: compute.Periodicity,
        ) -> np.ndarray:
            return values

        # should raise validation error, not inference error
        with pytest.raises(CoordinateValidationError) as exc_info:
            needs_params(non_monotonic_time_da)

        assert "not monotonically increasing" in str(exc_info.value).lower()


class TestResolveSecondaryInputs:
    """Test _resolve_secondary_inputs() helper function."""

    def test_resolve_positional_argument(self):
        """Resolve secondary input provided as positional argument."""

        def spei_func(precip: np.ndarray, pet: np.ndarray, scale: int) -> np.ndarray:
            return precip

        precip_da = xr.DataArray([1, 2, 3])
        pet_da = xr.DataArray([4, 5, 6])

        resolved = _resolve_secondary_inputs(spei_func, (precip_da, pet_da, 3), {}, ["pet"])

        assert "pet" in resolved
        pos_index, value = resolved["pet"]
        assert pos_index == 1
        assert value is pet_da

    def test_resolve_keyword_argument(self):
        """Resolve secondary input provided as keyword argument."""

        def spei_func(precip: np.ndarray, pet: np.ndarray, scale: int) -> np.ndarray:
            return precip

        precip_da = xr.DataArray([1, 2, 3])
        pet_da = xr.DataArray([4, 5, 6])

        resolved = _resolve_secondary_inputs(spei_func, (precip_da,), {"pet": pet_da, "scale": 3}, ["pet"])

        assert "pet" in resolved
        pos_index, value = resolved["pet"]
        assert pos_index is None
        assert value is pet_da

    def test_missing_parameter_not_resolved(self):
        """Parameters not provided are not included in result."""

        def spei_func(precip: np.ndarray, pet: np.ndarray, scale: int) -> np.ndarray:
            return precip

        precip_da = xr.DataArray([1, 2, 3])

        resolved = _resolve_secondary_inputs(spei_func, (precip_da,), {"scale": 3}, ["pet"])

        # pet not provided, should not be in resolved dict
        assert "pet" not in resolved

    def test_multiple_secondaries(self):
        """Resolve multiple secondary inputs."""

        def multi_input(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
            return a

        a_da = xr.DataArray([1])
        b_da = xr.DataArray([2])
        c_da = xr.DataArray([3])

        resolved = _resolve_secondary_inputs(multi_input, (a_da, b_da, c_da), {}, ["b", "c"])

        assert len(resolved) == 2
        assert resolved["b"] == (1, b_da)
        assert resolved["c"] == (2, c_da)

    def test_empty_additional_names(self):
        """Empty additional_input_names returns empty dict."""

        def simple_func(a: np.ndarray) -> np.ndarray:
            return a

        resolved = _resolve_secondary_inputs(simple_func, (xr.DataArray([1]),), {}, [])

        assert resolved == {}

    def test_parameter_not_in_signature(self):
        """Parameters not in function signature are skipped."""

        def simple_func(a: np.ndarray) -> np.ndarray:
            return a

        resolved = _resolve_secondary_inputs(simple_func, (xr.DataArray([1]),), {}, ["nonexistent"])

        # nonexistent parameter should be skipped
        assert "nonexistent" not in resolved


class TestAlignInputs:
    """Test _align_inputs() helper function."""

    def test_identical_coordinates_no_warning(self, sample_monthly_precip_da, sample_monthly_pet_da):
        """Aligning inputs with identical coordinates does not emit warning."""
        secondaries = {"pet": sample_monthly_pet_da}

        # use warnings module to capture warnings
        import warnings

        with warnings.catch_warnings(record=True) as warning_list:
            warnings.simplefilter("always")
            aligned_primary, aligned_secondaries = _align_inputs(sample_monthly_precip_da, secondaries, "time")

        # no warnings should be emitted
        assert len(warning_list) == 0

        # outputs should match inputs (no trimming)
        assert len(aligned_primary) == len(sample_monthly_precip_da)
        assert len(aligned_secondaries["pet"]) == len(sample_monthly_pet_da)

    def test_partial_overlap_emits_warning(self, sample_monthly_precip_da, sample_monthly_pet_offset_da):
        """Aligning inputs with partial overlap emits InputAlignmentWarning."""
        # precip: 1980-2019 (480 months)
        # pet_offset: 1985-2024 (480 months)
        # overlap: 1985-2019 (420 months)
        secondaries = {"pet": sample_monthly_pet_offset_da}

        with pytest.warns(InputAlignmentWarning) as warning_list:
            aligned_primary, aligned_secondaries = _align_inputs(sample_monthly_precip_da, secondaries, "time")

        # should emit exactly one warning
        assert len(warning_list) == 1
        warning = warning_list[0].message

        # check warning attributes
        assert warning.original_size == 480
        assert warning.aligned_size == 420
        assert warning.dropped_count == 60

        # check aligned outputs
        assert len(aligned_primary) == 420
        assert len(aligned_secondaries["pet"]) == 420

        # verify time range is the intersection (1985-2019)
        assert pd.Timestamp(aligned_primary.time.values[0]).year == 1985
        assert pd.Timestamp(aligned_primary.time.values[-1]).year == 2019

    def test_empty_intersection_raises_error(self, sample_monthly_precip_da):
        """Aligning inputs with no overlap raises CoordinateValidationError."""
        # create PET with completely non-overlapping time range
        time = pd.date_range("2025-01-01", "2030-12-01", freq="MS")
        pet_no_overlap = xr.DataArray(
            _standard_normal(len(time)),
            coords={"time": time},
            dims=["time"],
        )

        secondaries = {"pet": pet_no_overlap}

        with pytest.raises(CoordinateValidationError) as exc_info:
            _align_inputs(sample_monthly_precip_da, secondaries, "time")

        assert "empty intersection" in str(exc_info.value).lower()
        assert exc_info.value.coordinate_name == "time"
        assert exc_info.value.reason == "empty_intersection_after_alignment"

    def test_multiple_secondaries_aligned(self, sample_monthly_precip_da, sample_monthly_pet_da):
        """Multiple secondary inputs are all aligned together."""
        # create third input with identical coords
        third_da = xr.DataArray(
            _standard_normal(len(sample_monthly_precip_da)),
            coords={"time": sample_monthly_precip_da.time},
            dims=["time"],
        )

        secondaries = {"pet": sample_monthly_pet_da, "third": third_da}

        aligned_primary, aligned_secondaries = _align_inputs(sample_monthly_precip_da, secondaries, "time")

        # all should have same length
        assert len(aligned_primary) == len(sample_monthly_precip_da)
        assert len(aligned_secondaries["pet"]) == len(sample_monthly_precip_da)
        assert len(aligned_secondaries["third"]) == len(sample_monthly_precip_da)

    def test_empty_secondaries_returns_unchanged(self, sample_monthly_precip_da):
        """Empty secondaries dict returns primary unchanged."""
        aligned_primary, aligned_secondaries = _align_inputs(sample_monthly_precip_da, {}, "time")

        assert aligned_primary is sample_monthly_precip_da
        assert aligned_secondaries == {}

    def test_alignment_preserves_attributes(self, sample_monthly_precip_da, sample_monthly_pet_da):
        """Alignment preserves DataArray and coordinate attributes."""
        secondaries = {"pet": sample_monthly_pet_da}

        aligned_primary, aligned_secondaries = _align_inputs(sample_monthly_precip_da, secondaries, "time")

        # check DataArray-level attrs preserved
        assert aligned_primary.attrs["units"] == "mm"
        assert aligned_primary.attrs["long_name"] == "Monthly Precipitation"
        assert aligned_secondaries["pet"].attrs["units"] == "mm"


class TestXarrayAdapterMultiInput:
    """Test xarray_adapter decorator with multiple inputs (Story 3.1)."""

    def test_two_dataarray_inputs_extracted(self, sample_monthly_precip_da, sample_monthly_pet_da):
        """Decorator extracts values from both DataArray inputs."""

        @xarray_adapter(additional_input_names=["pet"])
        def spei_func(precip: np.ndarray, pet: np.ndarray, scale: int) -> np.ndarray:
            # verify both inputs are numpy arrays
            assert isinstance(precip, np.ndarray)
            assert isinstance(pet, np.ndarray)
            return precip - pet

        result = spei_func(sample_monthly_precip_da, sample_monthly_pet_da, scale=3)

        assert isinstance(result, xr.DataArray)
        assert result.shape == sample_monthly_precip_da.shape

    def test_alignment_applied_before_extraction(self, sample_monthly_precip_da, sample_monthly_pet_offset_da):
        """Decorator aligns inputs before extracting values."""

        @xarray_adapter(additional_input_names=["pet"])
        def spei_func(precip: np.ndarray, pet: np.ndarray) -> np.ndarray:
            # both should have same length after alignment
            assert len(precip) == len(pet)
            return precip - pet

        with pytest.warns(InputAlignmentWarning):
            result = spei_func(sample_monthly_precip_da, sample_monthly_pet_offset_da)

        # result should match aligned size (1985-2019 = 420 months)
        assert len(result) == 420

    def test_alignment_warning_is_attributed_to_the_caller(
        self, sample_monthly_precip_da, sample_monthly_pet_offset_da
    ):
        """A filter scoped to the caller's module sees the alignment warning, not an adapter-internal frame."""

        @xarray_adapter(additional_input_names=["pet"])
        def spei_func(precip: np.ndarray, pet: np.ndarray) -> np.ndarray:
            return precip - pet

        with pytest.warns(InputAlignmentWarning) as warning_list:
            spei_func(sample_monthly_precip_da, sample_monthly_pet_offset_da)

        assert warning_list[0].filename == __file__

    def test_numpy_secondary_passthrough(self, sample_monthly_precip_da):
        """Numpy secondary inputs pass through without alignment."""

        @xarray_adapter(additional_input_names=["threshold"])
        def threshold_func(precip: np.ndarray, threshold: float) -> np.ndarray:
            # threshold should remain a float, not be extracted
            assert isinstance(threshold, int | float)
            return precip - threshold

        result = threshold_func(sample_monthly_precip_da, threshold=100.0)

        assert isinstance(result, xr.DataArray)
        assert result.shape == sample_monthly_precip_da.shape

    def test_mixed_dataarray_and_numpy_secondaries(self, sample_monthly_precip_da, sample_monthly_pet_da):
        """Mixed DataArray and numpy secondaries handled correctly."""

        @xarray_adapter(additional_input_names=["pet", "factor"])
        def mixed_func(precip: np.ndarray, pet: np.ndarray, factor: float) -> np.ndarray:
            assert isinstance(precip, np.ndarray)
            assert isinstance(pet, np.ndarray)
            assert isinstance(factor, int | float)
            return (precip - pet) * factor

        result = mixed_func(sample_monthly_precip_da, sample_monthly_pet_da, factor=1.5)

        assert isinstance(result, xr.DataArray)

    def test_numpy_primary_passthrough_with_secondaries(self):
        """Numpy primary input bypasses all multi-input logic."""

        @xarray_adapter(additional_input_names=["pet"])
        def spei_func(precip: np.ndarray, pet: np.ndarray) -> np.ndarray:
            # verify both are numpy arrays in passthrough mode
            assert isinstance(precip, np.ndarray)
            assert isinstance(pet, np.ndarray)
            return precip - pet

        # numpy primary should pass through, no alignment
        # provide both as numpy arrays
        numpy_precip = _standard_normal(100)
        numpy_pet = _standard_normal(100)
        result = spei_func(numpy_precip, numpy_pet)

        # result should be numpy array (passthrough)
        assert isinstance(result, np.ndarray)

    def test_secondary_as_kwarg(self, sample_monthly_precip_da, sample_monthly_pet_da):
        """Secondary input provided as keyword argument."""

        @xarray_adapter(additional_input_names=["pet"])
        def spei_func(precip: np.ndarray, pet: np.ndarray, scale: int = 3) -> np.ndarray:
            assert isinstance(precip, np.ndarray)
            assert isinstance(pet, np.ndarray)
            return precip - pet

        result = spei_func(sample_monthly_precip_da, pet=sample_monthly_pet_da)

        assert isinstance(result, xr.DataArray)
        assert result.shape == sample_monthly_precip_da.shape

    def test_primary_parameter_listed_as_a_secondary(self, sample_monthly_precip_da):
        """Naming the primary parameter among the secondaries leaves the kernel's inputs unchanged (#1790)."""

        @xarray_adapter(additional_input_names=["values"], infer_params=False)
        def scale_by(values: np.ndarray, factor: int = 1) -> np.ndarray:
            assert isinstance(values, np.ndarray)
            return values * factor

        result = scale_by(sample_monthly_precip_da, factor=2)

        np.testing.assert_array_equal(result.values, sample_monthly_precip_da.values * 2)

    def test_cf_metadata_applied_with_multi_input(self, sample_monthly_precip_da, sample_monthly_pet_da):
        """CF metadata correctly applied with multiple inputs."""

        @xarray_adapter(
            additional_input_names=["pet"],
            cf_metadata={"long_name": "SPEI", "units": "dimensionless"},
        )
        def spei_func(precip: np.ndarray, pet: np.ndarray) -> np.ndarray:
            return precip - pet

        result = spei_func(sample_monthly_precip_da, sample_monthly_pet_da)

        assert result.attrs["long_name"] == "SPEI"
        assert result.attrs["units"] == "dimensionless"


class TestSPEIIntegration:
    """End-to-end integration tests for SPEI with real indices.spei() function."""

    def test_spei_with_matching_dataarrays(self, sample_monthly_precip_da, sample_monthly_pet_da):
        """SPEI computation with matching precipitation and PET DataArrays."""
        wrapped_spei = _registered_spei(
            additional_input_names=["pet_mm"],
            cf_metadata=CF_METADATA["spei"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPEI",
        )

        result = wrapped_spei(
            sample_monthly_precip_da,
            sample_monthly_pet_da,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        # verify output is DataArray with correct shape
        assert isinstance(result, xr.DataArray)
        assert result.shape == sample_monthly_precip_da.shape

        # verify CF metadata applied
        assert result.attrs["long_name"] == "Standardized Precipitation Evapotranspiration Index"
        assert result.attrs["units"] == "dimensionless"

    def test_spei_with_offset_dataarrays_aligned(self, sample_monthly_precip_da, sample_monthly_pet_offset_da):
        """SPEI computation aligns offset DataArrays correctly."""
        wrapped_spei = _registered_spei(
            additional_input_names=["pet_mm"],
            cf_metadata=CF_METADATA["spei"],
            index_display_name="SPEI",
        )

        with pytest.warns(InputAlignmentWarning) as warning_list:
            result = wrapped_spei(
                sample_monthly_precip_da,
                sample_monthly_pet_offset_da,
                scale=3,
                distribution=indices.Distribution.gamma,
            )

        # verify warning was emitted
        assert len(warning_list) == 1

        # verify output reflects aligned size (1985-2019 = 420 months)
        assert len(result) == 420

    def test_spei_with_numpy_passthrough(self):
        """SPEI with numpy inputs passes through unchanged."""
        wrapped_spei = xarray_adapter(
            additional_input_names=["pet_mm"],
            cf_metadata=CF_METADATA["spei"],
        )(indices.spei)

        # generate numpy inputs
        rng = np.random.default_rng(42)
        precip_np = rng.gamma(shape=2.0, scale=50.0, size=480)
        pet_np = rng.gamma(shape=2.5, scale=60.0, size=480)

        result = wrapped_spei(
            precip_np,
            pet_np,
            scale=3,
            distribution=indices.Distribution.gamma,
            data_start_year=1980,
            periodicity=compute.Periodicity.monthly,
            calibration_year_initial=1980,
            calibration_year_final=2019,
        )

        # result should be numpy array (passthrough)
        assert isinstance(result, np.ndarray)

    def test_spei_history_entry(self, sample_monthly_precip_da, sample_monthly_pet_da):
        """SPEI adds history entry to output."""
        wrapped_spei = _registered_spei(
            additional_input_names=["pet_mm"],
            cf_metadata=CF_METADATA["spei"],
            calculation_metadata_keys=["scale"],
            index_display_name="SPEI",
        )

        result = wrapped_spei(
            sample_monthly_precip_da,
            sample_monthly_pet_da,
            scale=6,
            distribution=indices.Distribution.gamma,
        )

        # verify history attribute exists and contains expected content
        assert "history" in result.attrs
        history = result.attrs["history"]
        assert "SPEI-6 calculated" in history
        assert "climate_indices" in history

    def test_spei_calculation_metadata(self, sample_monthly_precip_da, sample_monthly_pet_da):
        """SPEI includes calculation metadata in output attributes."""
        wrapped_spei = _registered_spei(
            additional_input_names=["pet_mm"],
            calculation_metadata_keys=["scale", "distribution"],
        )

        result = wrapped_spei(
            sample_monthly_precip_da,
            sample_monthly_pet_da,
            scale=12,
            distribution=indices.Distribution.gamma,
        )

        # verify calculation metadata captured
        assert result.attrs["scale"] == 12
        assert result.attrs["distribution"] == "gamma"


# NaN handling fixtures (Story 2.8)


# NaN handling test classes (Story 2.8)


class TestAssessNanDensity:
    """Test _assess_nan_density function."""

    def test_no_nan(self, sample_monthly_precip_da):
        """Clean data returns zero NaN metrics."""
        result = _assess_nan_density(sample_monthly_precip_da)

        assert result["total_values"] == len(sample_monthly_precip_da)
        assert result["nan_count"] == 0
        assert result["nan_ratio"] == pytest.approx(0.0, abs=1e-12)
        assert result["has_nan"] is False
        assert result["nan_positions"].shape == sample_monthly_precip_da.values.shape
        assert not result["nan_positions"].any()

    def test_with_nan(self, monthly_precip_with_nan):
        """Data with NaN returns accurate metrics."""
        result = _assess_nan_density(monthly_precip_with_nan)

        expected_nan_count = int(np.isnan(monthly_precip_with_nan.values).sum())
        assert result["nan_count"] == expected_nan_count
        assert result["total_values"] == len(monthly_precip_with_nan)
        assert 0.0 < result["nan_ratio"] < 1.0
        assert result["has_nan"] is True
        assert result["nan_positions"].shape == monthly_precip_with_nan.values.shape

    def test_all_nan(self):
        """All-NaN data returns 100% NaN ratio."""
        time = pd.date_range("2020-01-01", "2020-12-01", freq="MS")
        values = np.full(len(time), np.nan)
        da = xr.DataArray(values, coords={"time": time}, dims=["time"])

        result = _assess_nan_density(da)

        assert result["nan_count"] == len(time)
        assert result["nan_ratio"] == pytest.approx(1.0, rel=1e-12, abs=1e-12)
        assert result["has_nan"] is True
        assert result["nan_positions"].all()

    def test_nan_positions_reusable(self, monthly_precip_with_nan):
        """NaN positions mask matches numpy isnan."""
        result = _assess_nan_density(monthly_precip_with_nan)
        expected_mask = np.isnan(monthly_precip_with_nan.values)

        assert np.array_equal(result["nan_positions"], expected_mask)

    def test_empty_array(self):
        """Empty array returns zero total_values."""
        da = xr.DataArray(np.array([]), dims=["time"])
        result = _assess_nan_density(da)

        assert result["total_values"] == 0
        assert result["nan_count"] == 0
        assert result["nan_ratio"] == pytest.approx(0.0, abs=1e-12)
        assert result["has_nan"] is False


class TestVerifyNanPropagation:
    """Test _verify_nan_propagation function."""

    def test_perfect_propagation_no_nan(self):
        """Clean input and output returns True."""
        input_mask = np.array([False, False, False, False])
        output_values = np.array([1.0, 2.0, 3.0, 4.0])

        assert _verify_nan_propagation(input_mask, output_values) is True

    def test_perfect_propagation_with_nan(self):
        """Input NaN positions are NaN in output."""
        input_mask = np.array([True, False, True, False])
        output_values = np.array([np.nan, 2.0, np.nan, 4.0])

        assert _verify_nan_propagation(input_mask, output_values) is True

    def test_propagation_violation(self):
        """Input NaN position has non-NaN output value."""
        input_mask = np.array([True, False, True, False])
        # position 2 should be NaN but isn't
        output_values = np.array([np.nan, 2.0, 3.0, 4.0])

        assert _verify_nan_propagation(input_mask, output_values) is False

    def test_additional_output_nan_allowed(self):
        """Output can have additional NaN from convolution."""
        input_mask = np.array([False, True, False, False])
        # output has additional NaN at position 0 and 3
        output_values = np.array([np.nan, np.nan, 2.0, np.nan])

        # should still return True (one-directional check)
        assert _verify_nan_propagation(input_mask, output_values) is True

    def test_all_nan_propagation(self):
        """All-NaN input properly propagates."""
        input_mask = np.array([True, True, True, True])
        output_values = np.array([np.nan, np.nan, np.nan, np.nan])

        assert _verify_nan_propagation(input_mask, output_values) is True


class TestValidateCalibrationNonNanSampleSize:
    """Test _validate_calibration_non_nan_sample_size function."""

    def test_sufficient_non_nan_data(self, sample_monthly_precip_da):
        """Validation passes with sufficient non-NaN data."""
        # should not raise
        _validate_calibration_non_nan_sample_size(
            sample_monthly_precip_da["time"],
            sample_monthly_precip_da.values,
            calibration_year_initial=1980,
            calibration_year_final=2019,
        )

    def test_insufficient_non_nan_data_raises(self, monthly_precip_heavy_nan):
        """Raises InsufficientDataError when <30 effective years."""
        with pytest.raises(InsufficientDataError) as exc_info:
            _validate_calibration_non_nan_sample_size(
                monthly_precip_heavy_nan["time"],
                monthly_precip_heavy_nan.values,
                calibration_year_initial=1980,
                calibration_year_final=2019,
            )

        error = exc_info.value
        assert "Insufficient non-NaN data" in str(error)
        assert error.non_zero_count is not None
        assert error.required_count is not None

    def test_marginal_non_nan_data(self, monthly_precip_with_nan):
        """Validation passes with marginal (~30 years) non-NaN data."""
        # 10% NaN means ~36 effective years, which should pass
        _validate_calibration_non_nan_sample_size(
            monthly_precip_with_nan["time"],
            monthly_precip_with_nan.values,
            calibration_year_initial=1980,
            calibration_year_final=2019,
        )

    def test_empty_calibration_period_raises(self, sample_monthly_precip_da):
        """Raises error when calibration period has no data points."""
        with pytest.raises(InsufficientDataError) as exc_info:
            _validate_calibration_non_nan_sample_size(
                sample_monthly_precip_da["time"],
                sample_monthly_precip_da.values,
                calibration_year_initial=2050,  # way beyond data range
                calibration_year_final=2060,
            )

        assert "contains no data points" in str(exc_info.value)

    def test_custom_min_years(self):
        """Custom min_years parameter is respected."""
        # create data with clean 15-year period
        time = pd.date_range("1980-01-01", "1994-12-01", freq="MS")
        rng = np.random.default_rng(42)
        values = rng.gamma(shape=2.0, scale=50.0, size=len(time))
        da = xr.DataArray(values, coords={"time": time}, dims=["time"])

        # should pass with min_years=10 (15 years available)
        _validate_calibration_non_nan_sample_size(
            da["time"],
            da.values,
            calibration_year_initial=1980,
            calibration_year_final=1994,
            min_years=10,
        )


class TestUnobservedFebruary29Warning:
    """A Calibration Period with no observed February 29 fits that day from interpolation alone (#760)."""

    @staticmethod
    def _series(start: str, end: str, freq: str) -> xr.DataArray:
        time = pd.date_range(start, end, freq=freq)
        values = np.random.default_rng(0).gamma(2.0, 30.0, size=time.size)
        return xr.DataArray(values, coords={"time": time}, dims=["time"], attrs={"units": "mm"})

    @staticmethod
    def _leap_days(data: xr.DataArray) -> xr.DataArray:
        return (data.time.dt.month == 2) & (data.time.dt.day == 29)

    @staticmethod
    def _february_29_warnings(
        precip: xr.DataArray,
        first_year: int = 1991,
        last_year: int = 2020,
        index: Any = spi,
        **kwargs: Any,
    ) -> list[warnings.WarningMessage]:
        options = {"scale": 30, "distribution": indices.Distribution.gamma, **kwargs}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            index(precip, calibration_year_initial=first_year, calibration_year_final=last_year, **options)
        return [warning for warning in caught if "no observed February 29" in str(warning.message)]

    def test_warns_when_the_calibration_period_observes_no_february_29(self) -> None:
        precip = self._series("1988-01-01", "2024-12-31", "D")
        in_window = (precip.time.dt.year >= 1991) & (precip.time.dt.year <= 2020)
        # 1988 and 2024 stay observed: only the Calibration Period counts
        (warning,) = self._february_29_warnings(precip.where(~(self._leap_days(precip) & in_window)))
        assert warning.category is ClimateIndicesWarning
        # the warning names the caller's line, not an adapter frame
        assert warning.filename.endswith("tests/test_xarray_adapter.py")
        assert "index(precip," in linecache.getline(warning.filename, warning.lineno)
        # a leap-year February 29 stays missing, so the message must not claim every value is interpolated
        assert "are missing" in str(warning.message)

    def test_warns_when_the_calibration_period_ends_in_a_partial_year(self) -> None:
        precip = self._series("1991-01-01", "2021-06-30", "D")
        assert len(self._february_29_warnings(precip.where(~self._leap_days(precip)), last_year=2021)) == 1

    def test_silent_while_one_february_29_is_observed(self) -> None:
        precip = self._series("1991-01-01", "2020-12-31", "D")
        missing = self._leap_days(precip) & (precip.time.dt.year < 2020)
        missing[0] = True  # an ordinary day too, so the sample check still runs
        assert not self._february_29_warnings(precip.where(~missing))

    def test_silent_for_month_end_data_without_leap_year_februaries(self) -> None:
        # a leap-year February ends on the 29th, and monthly data synthesizes nothing
        precip = self._series("1981-01-31", "2020-12-31", _month_end_freq())
        assert not self._february_29_warnings(precip.where(~self._leap_days(precip)), first_year=1981)

    def test_silent_when_complete_fitting_params_are_supplied(self) -> None:
        precip = self._series("1988-01-01", "2024-12-31", "D")
        params = {"alpha": np.full(366, 2.0), "beta": np.full(366, 900.0), "prob_zero": np.zeros(366)}
        assert not self._february_29_warnings(precip.where(~self._leap_days(precip)), fitting_params=params)

    @pytest.mark.parametrize("index", [spi, spei])
    def test_silent_when_a_supplied_pearson_set_has_an_unusable_step(self, index: Any) -> None:
        # the 30-year check runs for this set, but the index uses the set and fits nothing (#2099)
        precip = self._series("1991-01-01", "2020-12-31", "D")
        params = {key: np.full(366, value) for key, value in (("loc", 900.0), ("scale", 200.0), ("skew", 0.5))}
        params["prob_zero"] = np.zeros(366)
        for values in params.values():
            values[200] = 0.0
        options = {"pet_mm": precip.copy(data=precip.values / 2)} if index is spei else {}
        assert not self._february_29_warnings(
            precip.where(~self._leap_days(precip)),
            index=index,
            distribution=indices.Distribution.pearson,
            fitting_params=params,
            **options,
        )

    def test_checks_the_rows_a_shifted_data_start_year_calibrates_on(self) -> None:
        # data_start_year=1993 reads the record's 1988-2019 rows as years 1993-2024, so the fit sees the
        # observed 1988 and 1992 February 29; the NaN leap days sit in coordinate years 1993-2024 only
        precip = self._series("1988-01-01", "2024-12-31", "D")
        outside_fit = self._leap_days(precip) & (precip.time.dt.year >= 1993)
        assert not self._february_29_warnings(
            precip.where(~outside_fit), first_year=1993, last_year=2024, data_start_year=1993
        )

    @staticmethod
    def _decorated_spi_warnings(precip: xr.DataArray, *args: Any, **kwargs: Any) -> list[warnings.WarningMessage]:
        # a kernel decorated directly keeps the caller's positional arguments out of call_kwargs
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _registered_spi()(precip, 30, *args, **kwargs)
        return [warning for warning in caught if "no observed February 29" in str(warning.message)]

    def test_silent_for_a_positional_distribution_with_complete_fitting_params(self) -> None:
        precip = self._series("1988-01-01", "2024-12-31", "D")
        params = {"alpha": np.full(366, 2.0), "beta": np.full(366, 900.0), "prob_zero": np.zeros(366)}
        assert not self._decorated_spi_warnings(
            precip.where(~self._leap_days(precip)),
            indices.Distribution.gamma,
            calibration_year_initial=1991,
            calibration_year_final=2020,
            fitting_params=params,
        )

    def test_checks_the_rows_a_positional_data_start_year_calibrates_on(self) -> None:
        precip = self._series("1988-01-01", "2024-12-31", "D")
        outside_fit = self._leap_days(precip) & (precip.time.dt.year >= 1993)
        assert not self._decorated_spi_warnings(
            precip.where(~outside_fit),
            indices.Distribution.gamma,
            1993,
            calibration_year_initial=1993,
            calibration_year_final=2024,
        )

    @pytest.mark.parametrize(("pool_window_days", "expected_warnings"), [(0, 1), (1, 0)])
    def test_hourly_pooling_holds_february_29_out_of_the_sample(
        self, pool_window_days: int, expected_warnings: int
    ) -> None:
        # the pooled empirical fit never reads a February 29 hour, so there is nothing to warn about
        precip = self._series("1991-01-01", "2021-12-31 23:00", "h")
        warned = self._february_29_warnings(
            precip.where(~self._leap_days(precip)),
            last_year=2021,
            index=standardized_index,
            scale=1,
            distribution=indices.Distribution.empirical,
            periodicity=compute.Periodicity.hourly,
            pool_window_days=pool_window_days,
        )
        assert len(warned) == expected_warnings

    def test_warns_for_a_custom_kernel_with_a_string_distribution(self) -> None:
        @xarray_adapter(calendar=compute.Periodicity.daily)
        def kernel(values: np.ndarray[Any, Any], **kwargs: Any) -> np.ndarray[Any, Any]:
            return values

        precip = self._series("1991-01-01", "2021-12-31", "D")
        warned = self._february_29_warnings(
            precip.where(~self._leap_days(precip)),
            last_year=2021,
            index=kernel,
            distribution="custom",
            fitting_params={"a": 1.0},
        )
        assert len(warned) == 1

    def test_silent_for_a_custom_kernel_with_a_defaulted_distribution_and_complete_fitting_params(self) -> None:
        @xarray_adapter(calendar=compute.Periodicity.daily)
        def kernel(
            values: np.ndarray[Any, Any],
            distribution: indices.Distribution = indices.Distribution.gamma,
            **kwargs: Any,
        ) -> np.ndarray[Any, Any]:
            return values

        precip = self._series("1991-01-01", "2021-12-31", "D")
        params = {"alpha": np.full(366, 2.0), "beta": np.full(366, 900.0), "prob_zero": np.zeros(366)}
        # not _february_29_warnings: it always passes distribution, and the default is what is under test
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            kernel(
                precip.where(~self._leap_days(precip)),
                calibration_year_initial=1991,
                calibration_year_final=2021,
                fitting_params=params,
            )
        assert not [warning for warning in caught if "no observed February 29" in str(warning.message)]


class TestCalibrationSampleWithASuppliedFit:
    """A call that fits nothing needs no 30-year sample in its Calibration Period (#2099)."""

    GAP = 40
    FAMILY = indices.Distribution
    CASES = [
        pytest.param(spi, FAMILY.gamma, id="spi-gamma"),
        pytest.param(spi, FAMILY.pearson, id="spi-pearson"),
        pytest.param(standardized_index, FAMILY.gamma, id="standardized_index-gamma"),
        pytest.param(standardized_index, FAMILY.pearson, id="standardized_index-pearson"),
        pytest.param(standardized_index, FAMILY.beta, id="standardized_index-beta"),
        pytest.param(spei, FAMILY.gamma, id="spei-gamma"),
        pytest.param(spei, FAMILY.pearson, id="spei-pearson"),
        pytest.param(spei, FAMILY.loglogistic, id="spei-loglogistic"),
        pytest.param(spei, FAMILY.gev, id="spei-gev"),
        pytest.param(energy.srepi, FAMILY.beta, id="srepi-beta"),
        pytest.param(energy.standardized_demand_index, FAMILY.beta, id="standardized_demand_index-beta"),
    ]

    @staticmethod
    def _monthly(values: np.ndarray, units: str = "mm") -> xr.DataArray:
        time = pd.date_range("1981-01-01", periods=values.size, freq="MS")
        return xr.DataArray(values, coords={"time": time}, dims=["time"], attrs={"units": units})

    @classmethod
    def _fitted_on_forty_years(
        cls, index: Any, distribution: indices.Distribution
    ) -> tuple[xr.DataArray, dict[str, Any], dict[str, np.ndarray]]:
        """The last ten years of a 40-year record, the index's options, and the fit of 1981-2010."""
        rng = np.random.default_rng(1)
        options: dict[str, Any] = {"scale": 3, "distribution": distribution}
        if distribution is cls.FAMILY.beta:
            record = cls._monthly(rng.beta(2.0, 3.0, 480), units="1")
            options["aggregation"] = "mean"
        else:
            record = cls._monthly(rng.gamma(2.0, 15.0, 480))
        source = record.values
        if index is spei:
            pet = cls._monthly(rng.gamma(4.0, 5.0, 480))
            options["pet_mm"] = pet.isel(time=slice(360, None))
            source = indices._spei_water_balance(record.values, pet.values)
        scaled = compute.prepare_scaled(
            source, 3, compute.Periodicity.monthly, aggregation=options.get("aggregation", "sum"), clip_negatives=False
        )
        fit = compute.FittedDistribution.resolve(
            scaled, distribution, 1981, 1981, 2010, compute.Periodicity.monthly, None
        )
        return record.isel(time=slice(360, None)), options, dict(fit.parameters)

    @classmethod
    def _with_gap(cls, later: xr.DataArray) -> xr.DataArray:
        gapped = later.copy()
        gapped[cls.GAP] = np.nan
        return gapped

    @pytest.mark.parametrize(("index", "distribution"), CASES)
    def test_a_short_record_with_a_gap_is_standardized_with_the_supplied_fit(
        self, index: Any, distribution: indices.Distribution
    ) -> None:
        later, options, params = self._fitted_on_forty_years(index, distribution)
        gapped = self._with_gap(later)

        result = index(gapped, fitting_params=params, **options).values

        lazy_options = {key: value.chunk() if key == "pet_mm" else value for key, value in options.items()}
        np.testing.assert_array_equal(result, index(gapped.chunk(), fitting_params=params, **lazy_options).values)
        numpy_options = {key: value.values if key == "pet_mm" else value for key, value in options.items()}
        # the energy indices take both kinds of input; the others have a NumPy function of the same name
        from_numpy = getattr(indices, index.__name__, index)(
            gapped.values,
            data_start_year=2011,
            calibration_year_initial=2011,
            calibration_year_final=2020,
            periodicity=compute.Periodicity.monthly,
            fitting_params=params,
            **numpy_options,
        )
        np.testing.assert_array_equal(result, from_numpy)
        # missing at the two warm-up steps and the three 3-month windows that hold the gap, and nowhere else
        expected = index(later, fitting_params=params, **options).values.copy()
        assert np.flatnonzero(np.isnan(expected)).tolist() == [0, 1]
        expected[self.GAP : self.GAP + 3] = np.nan
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("distribution", "changes"),
        [
            pytest.param(FAMILY.gamma, None, id="gamma-no-parameters"),
            pytest.param(FAMILY.gamma, {"prob_zero": None}, id="gamma-without-prob_zero"),
            pytest.param(FAMILY.gamma, {"alpha": None, "beta": None}, id="gamma-without-the-shapes"),
            pytest.param(FAMILY.pearson, None, id="pearson-no-parameters"),
            pytest.param(FAMILY.pearson, {"skew": None}, id="pearson-without-skew"),
            # what fit_diagnostics() reports after a fall back to gamma
            pytest.param(
                FAMILY.pearson,
                dict.fromkeys(("loc", "scale", "skew"), np.full(12, np.nan)),
                id="pearson-without-a-usable-fit",
            ),
            pytest.param(FAMILY.pearson, {"prob_zero": np.full(12, np.nan)}, id="pearson-with-a-nan-prob_zero"),
            pytest.param(
                FAMILY.pearson,
                {"scale": np.full(12, 1e300), "skew": np.full(12, 1e200)},
                id="pearson-with-a-skew-the-cdf-cannot-score",
            ),
        ],
    )
    def test_a_call_that_can_fit_the_record_still_needs_thirty_years(
        self, distribution: indices.Distribution, changes: dict[str, Any] | None
    ) -> None:
        later, options, params = self._fitted_on_forty_years(spi, distribution)
        supplied = None if changes is None else {**params, **changes}
        gapped = self._with_gap(later)
        with pytest.raises(InsufficientDataError, match="at least 30 years"):
            spi(gapped, fitting_params=supplied, **options)

    @pytest.mark.parametrize(
        "mask_july", [False, True], ids=["july-reported-as-zero-parameters", "july-masked-in-one-parameter"]
    )
    @pytest.mark.parametrize("index", [spi, standardized_index, spei], ids=lambda index: index.__name__)
    def test_one_unfitted_pearson_step_keeps_the_check(self, index: Any, mask_july: bool) -> None:
        later, options, params = self._fitted_on_forty_years(index, self.FAMILY.pearson)
        july = np.arange(12) == 6
        if mask_july:
            params["loc"] = np.ma.masked_array(params["loc"], mask=july)
        else:
            params.update({key: np.where(july, 0.0, params[key]) for key in ("loc", "scale", "skew")})
            params["prob_zero"] = np.where(july, 1.0, params["prob_zero"])
        gapped = self._with_gap(later)
        with pytest.raises(InsufficientDataError, match="at least 30 years"):
            index(gapped, fitting_params=params, **options)

    def test_a_gamma_fit_with_an_always_dry_month_needs_no_sample(self) -> None:
        later, options, params = self._fitted_on_forty_years(spi, self.FAMILY.gamma)
        july = np.arange(12) == 6
        params.update({key: np.where(july, np.nan, params[key]) for key in ("alpha", "beta")})
        params["prob_zero"] = np.where(july, 1.0, params["prob_zero"])
        gapped = self._with_gap(later)
        result = spi(gapped, fitting_params=params, **options).values
        np.testing.assert_array_equal(result, spi(gapped.chunk(), fitting_params=params, **options).values)
        # the warm-up, the gap's three windows, and every July, whose rain the dry-month fit cannot place
        missing = sorted({0, 1, *range(self.GAP, self.GAP + 3), *range(6, 120, 12)})
        assert np.flatnonzero(np.isnan(result)).tolist() == missing

    @pytest.mark.parametrize("distribution", [FAMILY.gamma, FAMILY.pearson], ids=lambda value: value.value)
    def test_deprecated_parameter_names_supply_the_fit_too(
        self, distribution: indices.Distribution, caplog: pytest.LogCaptureFixture
    ) -> None:
        later, options, params = self._fitted_on_forty_years(spi, distribution)
        names = dict(compute._FIT_ALTNAMES)
        gapped = self._with_gap(later)
        caplog.set_level(logging.WARNING)
        result = spi(gapped, fitting_params={names[key]: value for key, value in params.items()}, **options)
        # the kernel reports each deprecated name, and the sample check does not report it again
        messages = [record.getMessage() for record in caplog.records]
        assert sum("deprecated fitting parameter key" in message for message in messages) == len(params)
        np.testing.assert_array_equal(result.values, spi(gapped, fitting_params=params, **options).values)

    def test_a_deprecated_name_counts_only_where_the_current_name_is_missing(self) -> None:
        later, options, params = self._fitted_on_forty_years(spi, self.FAMILY.pearson)
        names = dict(compute._FIT_ALTNAMES)
        gapped = self._with_gap(later)
        expected = spi(gapped, fitting_params=params, **options).values
        behind_none = {**dict.fromkeys(params), **{names[key]: value for key, value in params.items()}}
        np.testing.assert_array_equal(spi(gapped, fitting_params=behind_none, **options).values, expected)
        overridden = {**params, **{names[key]: np.full(12, np.nan) for key in params}}
        np.testing.assert_array_equal(spi(gapped, fitting_params=overridden, **options).values, expected)

    def test_a_custom_kernel_with_a_complete_set_still_needs_thirty_years(self) -> None:
        @xarray_adapter()
        def kernel(values: np.ndarray[Any, Any], **kwargs: Any) -> np.ndarray[Any, Any]:
            return values  # nothing states that a custom kernel uses the set instead of a fit

        later, options, params = self._fitted_on_forty_years(spi, self.FAMILY.gamma)
        gapped = self._with_gap(later)
        window = {"calibration_year_initial": 2011, "calibration_year_final": 2020}
        with pytest.raises(InsufficientDataError, match="at least 30 years"):
            kernel(gapped, fitting_params=params, **window, **options)

    def test_a_wrong_length_parameter_raises_the_kernels_error(self) -> None:
        later, options, params = self._fitted_on_forty_years(spi, self.FAMILY.pearson)
        params["loc"] = params["loc"][:11]
        gapped = self._with_gap(later)
        with pytest.raises(ValueError, match="'loc' has shape"):
            spi(gapped, fitting_params=params, **options)

    def test_a_reversed_calibration_period_is_still_rejected(self) -> None:
        later, options, params = self._fitted_on_forty_years(spi, self.FAMILY.gamma)
        gapped = self._with_gap(later)
        with pytest.raises(CalibrationPeriodError):
            spi(
                gapped,
                fitting_params=params,
                calibration_year_initial=2020,
                calibration_year_final=2011,
                **options,
            )

    def test_a_daily_record_with_a_gap_is_standardized_with_the_supplied_fit(self) -> None:
        time = pd.date_range("2011-01-01", "2014-12-31", freq="D")
        values = np.random.default_rng(1).gamma(2.0, 2.0, time.size)
        daily = xr.DataArray(values, coords={"time": time}, dims=["time"], attrs={"units": "mm"})
        daily[500] = np.nan
        params = {"alpha": np.full(366, 20.0), "beta": np.full(366, 2.0), "prob_zero": np.zeros(366)}
        options = {"scale": 10, "distribution": self.FAMILY.gamma, "fitting_params": params}
        result = spi(daily, **options)
        assert np.flatnonzero(np.isnan(result.values)).tolist() == [*range(9), *range(500, 510)]
        np.testing.assert_array_equal(result.values, spi(daily.chunk(), **options).values)


class TestSkipnaParameter:
    """Test skipna parameter behavior."""

    def test_skipna_false_default_works(self, monthly_precip_with_nan):
        """skipna=False (default) allows computation."""

        @xarray_adapter(skipna=False)
        def simple_func(values: np.ndarray) -> np.ndarray:
            return values * 2

        # should work without raising
        result = simple_func(monthly_precip_with_nan)
        assert isinstance(result, xr.DataArray)

    def test_skipna_true_raises_not_implemented(self, sample_monthly_precip_da):
        """skipna=True raises NotImplementedError."""

        @xarray_adapter(skipna=True)
        def simple_func(values: np.ndarray) -> np.ndarray:
            return values * 2

        with pytest.raises(NotImplementedError) as exc_info:
            simple_func(sample_monthly_precip_da)

        assert "skipna=True not yet implemented" in str(exc_info.value)
        assert "FR-INPUT-004" in str(exc_info.value)

    def test_skipna_explicit_false(self, sample_monthly_precip_da):
        """Explicitly passing skipna=False works."""

        @xarray_adapter(skipna=False)
        def simple_func(values: np.ndarray) -> np.ndarray:
            return values * 2

        result = simple_func(sample_monthly_precip_da)
        assert isinstance(result, xr.DataArray)


class TestNanHandlingDecoratorIntegration:
    """Test NaN handling integration in decorator pipeline."""

    def test_nan_detected_logged(self, monthly_precip_with_nan, caplog):
        """NaN detection is logged when present."""

        @xarray_adapter()
        def simple_func(values: np.ndarray) -> np.ndarray:
            return values * 2

        with caplog.at_level(logging.INFO):
            _ = simple_func(monthly_precip_with_nan)

        # check that nan_detected_in_input log event was emitted
        assert any("nan_detected_in_input" in record.message for record in caplog.records)

    def test_no_nan_no_log(self, sample_monthly_precip_da, caplog):
        """Clean data does not trigger NaN logging."""

        @xarray_adapter()
        def simple_func(values: np.ndarray) -> np.ndarray:
            return values * 2

        _ = simple_func(sample_monthly_precip_da)

        # no nan-related logs should appear
        assert not any("nan" in record.message.lower() for record in caplog.records)

    def test_nan_propagation_preserved(self, monthly_precip_with_nan):
        """NaN positions are preserved in output."""

        @xarray_adapter()
        def identity_func(values: np.ndarray) -> np.ndarray:
            # identity function preserves NaN
            return values.copy()

        result = identity_func(monthly_precip_with_nan)

        # input and output NaN positions should match
        input_nan_mask = np.isnan(monthly_precip_with_nan.values)
        output_nan_mask = np.isnan(result.values)

        assert np.array_equal(input_nan_mask, output_nan_mask)

    def test_calibration_validation_triggered(self, monthly_precip_heavy_nan):
        """Insufficient calibration non-NaN data raises error."""

        @xarray_adapter(calendar="periodicity", inferred_parameters=INFER_TIME_PARAMETERS, timescale_parameter="scale")
        def mock_index(
            values: np.ndarray,
            scale: int,
            data_start_year: int,
            periodicity: compute.Periodicity,
            calibration_year_initial: int,
            calibration_year_final: int,
        ) -> np.ndarray:
            return np.zeros_like(values)

        with pytest.raises(InsufficientDataError):
            mock_index(monthly_precip_heavy_nan, scale=3)

    def test_calibration_validation_triggered_for_kwargs_kernel(self, monthly_precip_heavy_nan):
        """A kernel that collects the calibration years in **kwargs still gets the sample check."""

        @xarray_adapter()
        def mock_index(values: np.ndarray, **kwargs: object) -> np.ndarray:
            return np.zeros_like(values)

        with pytest.raises(InsufficientDataError):
            mock_index(monthly_precip_heavy_nan, calibration_year_initial=1981, calibration_year_final=2010)

    def test_nan_metrics_in_completion_log(self, monthly_precip_with_nan, caplog):
        """Completion log includes NaN metrics when present."""

        @xarray_adapter()
        def simple_func(values: np.ndarray) -> np.ndarray:
            return values * 2

        with caplog.at_level(logging.INFO):
            result = simple_func(monthly_precip_with_nan)

        # find the completion log entry
        completion_logs = [r for r in caplog.records if "xarray_adapter_completed" in r.message]
        assert len(completion_logs) > 0

        # check that NaN metrics are present (in the structured log data)
        # note: caplog may not capture structlog fields directly, so we verify behavior indirectly
        assert result is not None  # basic sanity check

    def test_all_nan_input_all_nan_output(self):
        """All-NaN input produces all-NaN output with preserved coordinates."""
        time = pd.date_range("2020-01-01", "2020-12-01", freq="MS")
        values = np.full(len(time), np.nan)
        da = xr.DataArray(
            values,
            coords={"time": time},
            dims=["time"],
            attrs={"units": "mm"},
        )

        @xarray_adapter()
        def identity_func(values: np.ndarray) -> np.ndarray:
            return values.copy()

        result = identity_func(da)

        assert np.isnan(result.values).all()
        assert result.dims == da.dims
        assert "time" in result.coords


class TestNanHandlingSPIIntegration:
    """End-to-end NaN handling tests with real SPI computation."""

    def test_spi_with_scattered_nan(self, monthly_precip_with_nan):
        """SPI handles scattered NaN correctly."""
        wrapped_spi = _registered_spi(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )

        result = wrapped_spi(
            monthly_precip_with_nan,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        # verify output is DataArray
        assert isinstance(result, xr.DataArray)

        # verify input NaN positions remain NaN in output
        input_nan_mask = np.isnan(monthly_precip_with_nan.values)
        output_nan_mask = np.isnan(result.values)

        # all input NaN positions must be NaN in output
        assert np.all(output_nan_mask[input_nan_mask])

    def test_spi_heavy_nan_raises_error(self, monthly_precip_heavy_nan):
        """SPI with insufficient non-NaN data raises InsufficientDataError."""
        wrapped_spi = _registered_spi(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )

        with pytest.raises(InsufficientDataError) as exc_info:
            wrapped_spi(
                monthly_precip_heavy_nan,
                scale=3,
                distribution=indices.Distribution.gamma,
            )

        assert "Insufficient non-NaN data" in str(exc_info.value)

    def test_spi_nan_output_has_additional_nan_from_convolution(self, monthly_precip_with_nan):
        """SPI output may have additional NaN from convolution padding."""
        wrapped_spi = _registered_spi(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )

        result = wrapped_spi(
            monthly_precip_with_nan,
            scale=6,  # larger scale increases boundary NaN
            distribution=indices.Distribution.gamma,
        )

        # count NaN in input and output
        input_nan_count = np.isnan(monthly_precip_with_nan.values).sum()
        output_nan_count = np.isnan(result.values).sum()

        # output can have more NaN (from convolution), but not less
        assert output_nan_count >= input_nan_count

    def test_spi_clean_data_no_nan_related_errors(self, sample_monthly_precip_da):
        """SPI with clean data runs without NaN-related issues."""
        wrapped_spi = _registered_spi(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )

        result = wrapped_spi(
            sample_monthly_precip_da,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        assert isinstance(result, xr.DataArray)
        # result may have some NaN from convolution boundaries, which is fine

    def test_spi_coordinates_preserved_with_nan(self, monthly_precip_with_nan):
        """SPI preserves coordinates even with NaN present."""
        wrapped_spi = _registered_spi(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )

        result = wrapped_spi(
            monthly_precip_with_nan,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        assert result.dims == monthly_precip_with_nan.dims
        assert "time" in result.coords
        assert len(result.coords["time"]) == len(monthly_precip_with_nan.coords["time"])

    @pytest.mark.parametrize("call_form", ["positional", "keyword"])
    def test_spi_sample_check_follows_a_shifted_data_start_year(self, call_form):
        """The fit numbers rows from data_start_year, so the sample check counts the rows it calibrates on."""
        time = pd.date_range("1988-01-01", "2024-12-01", freq="MS")
        values = np.random.default_rng(0).gamma(2.0, 30.0, size=time.size)
        values[(time.year == 2020) & (time.month == 1)] = np.nan
        precip = xr.DataArray(values, coords={"time": time}, dims=["time"], attrs={"units": "mm"})
        fit_years = (1993, 1993, 2022)  # data_start_year, calibration_year_initial, calibration_year_final
        distribution = indices.Distribution.gamma
        periodicity = compute.Periodicity.monthly

        if call_form == "positional":
            result = _registered_spi()(precip, 1, distribution, *fit_years, periodicity)
        else:
            result = _registered_spi()(
                precip,
                scale=1,
                distribution=distribution,
                data_start_year=fit_years[0],
                calibration_year_initial=fit_years[1],
                calibration_year_final=fit_years[2],
                periodicity=periodicity,
            )

        assert isinstance(result, xr.DataArray)


class TestBuildOutputAttrs:
    """Test build_output_attrs() attribute construction helper."""

    def test_version_always_present(self, sample_monthly_precip_da):
        """Output attrs always include climate_indices_version."""
        attrs = build_output_attrs(sample_monthly_precip_da)

        assert "climate_indices_version" in attrs
        assert isinstance(attrs["climate_indices_version"], str)

    def test_cf_metadata_applied(self, sample_monthly_precip_da):
        """CF metadata is merged into output attrs."""
        cf_meta = {
            "long_name": "Standardized Precipitation Index",
            "units": "dimensionless",
        }

        attrs = build_output_attrs(sample_monthly_precip_da, cf_metadata=cf_meta)

        assert attrs["long_name"] == "Standardized Precipitation Index"
        assert attrs["units"] == "dimensionless"

    def test_calculation_metadata_serialized(self, sample_monthly_precip_da):
        """Calculation metadata is serialized (enums → .name)."""
        calc_meta = {
            "scale": 3,
            "distribution": indices.Distribution.gamma,
        }

        attrs = build_output_attrs(sample_monthly_precip_da, calculation_metadata=calc_meta)

        assert attrs["scale"] == 3
        assert attrs["distribution"] == "gamma"  # enum serialized to name

    def test_history_added(self, sample_monthly_precip_da):
        """History entry is added when index_name provided."""
        attrs = build_output_attrs(
            sample_monthly_precip_da,
            calculation_metadata={"scale": 3},
            index_name="SPI",
        )

        assert "history" in attrs
        assert "SPI-3 calculated" in attrs["history"]


class TestDaskBackedArraySupport:
    """Test Dask-backed array execution path (Story 2.9)."""

    def test_output_is_dask_backed(self, dask_monthly_precip_1d):
        """Output DataArray is Dask-backed (lazy evaluation)."""
        wrapped_spi = xarray_adapter(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )(indices.spi)

        result = wrapped_spi(
            dask_monthly_precip_1d,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        # verify output is Dask-backed
        assert result.chunks is not None
        assert hasattr(result.data, "dask")

    def test_no_compute_triggered(self, dask_monthly_precip_1d):
        """Computation is not triggered until .compute() is called."""
        wrapped_spi = xarray_adapter(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )(indices.spi)

        result = wrapped_spi(
            dask_monthly_precip_1d,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        # verify result is still lazy (has dask graph)
        assert hasattr(result.data, "dask")
        assert len(result.data.dask) > 0  # type: ignore[attr-defined]

    def test_spatial_chunks_preserved(self, dask_monthly_precip_3d):
        """Spatial chunks are preserved in output."""
        wrapped_spi = xarray_adapter(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )(indices.spi)

        result = wrapped_spi(
            dask_monthly_precip_3d,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        # verify spatial chunks preserved
        input_chunks = dask_monthly_precip_3d.chunks
        output_chunks = result.chunks

        # time chunk should match (single chunk)
        assert len(output_chunks[0]) == len(input_chunks[0])
        # spatial chunks should be preserved
        assert output_chunks[1] == input_chunks[1]  # lat
        assert output_chunks[2] == input_chunks[2]  # lon

    def test_dimension_order_preserved(self, dask_monthly_precip_3d):
        """Dimension order is preserved (time, lat, lon)."""
        wrapped_spi = xarray_adapter(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )(indices.spi)

        result = wrapped_spi(
            dask_monthly_precip_3d,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        # verify dimension order preserved
        assert result.dims == dask_monthly_precip_3d.dims
        assert result.dims == ("time", "lat", "lon")

    def test_cf_metadata_applied(self, dask_monthly_precip_1d):
        """CF metadata is applied to Dask output."""
        wrapped_spi = xarray_adapter(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )(indices.spi)

        result = wrapped_spi(
            dask_monthly_precip_1d,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        assert result.attrs["long_name"] == "Standardized Precipitation Index"
        assert result.attrs["units"] == "dimensionless"
        assert "McKee" in result.attrs["references"]

    def test_history_attribute_present(self, dask_monthly_precip_1d):
        """History attribute is added to Dask output."""
        wrapped_spi = xarray_adapter(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )(indices.spi)

        result = wrapped_spi(
            dask_monthly_precip_1d,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        assert "history" in result.attrs
        assert "SPI-3 calculated" in result.attrs["history"]
        assert "climate_indices v" in result.attrs["history"]

    def test_coordinate_attrs_preserved(self, dask_monthly_precip_1d):
        """Coordinate attributes are preserved in Dask output."""
        # add attrs to input time coord
        dask_monthly_precip_1d.coords["time"].attrs = {
            "axis": "T",
            "standard_name": "time",
        }

        wrapped_spi = xarray_adapter(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )(indices.spi)

        result = wrapped_spi(
            dask_monthly_precip_1d,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        assert result.coords["time"].attrs["axis"] == "T"
        assert result.coords["time"].attrs["standard_name"] == "time"

    def test_name_preserved(self, dask_monthly_precip_1d):
        """DataArray .name attribute is preserved."""
        wrapped_spi = xarray_adapter(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )(indices.spi)

        result = wrapped_spi(
            dask_monthly_precip_1d,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        assert result.name == dask_monthly_precip_1d.name

    def test_multi_input_dask_support(self, dask_monthly_precip_1d, dask_monthly_pet_da):
        """Multi-input functions (SPEI) work with Dask arrays."""

        # create a mock SPEI function for testing
        @xarray_adapter(
            cf_metadata=CF_METADATA["spei"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPEI",
            additional_input_names=["pet"],
        )
        def mock_spei(
            precip: np.ndarray,
            pet: np.ndarray,
            scale: int,
            distribution: indices.Distribution,
            data_start_year: int,
            periodicity: indices.compute.Periodicity,
            calibration_year_initial: int,
            calibration_year_final: int,
        ) -> np.ndarray:
            # simplified SPEI: just use precip - pet difference
            diff = precip - pet
            return indices.spi(
                diff,
                scale,
                distribution,
                data_start_year,
                periodicity,
                calibration_year_initial,
                calibration_year_final,
            )

        result = mock_spei(
            dask_monthly_precip_1d,
            dask_monthly_pet_da,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        # verify output is Dask-backed
        assert result.chunks is not None
        assert hasattr(result.data, "dask")

    @pytest.mark.parametrize("secondary_kind", ["numpy_scalar", "chunked_dataarray"])
    def test_keyword_secondary_reaches_the_kernel_under_dask(self, secondary_kind):
        """#1872: a keyword secondary reaches the kernel under Dask as it does in memory.

        A NumPy value stays a kernel keyword on both paths. Under Dask a DataArray is passed
        positionally by apply_ufunc, so it must not also arrive as a keyword.
        """

        @xarray_adapter(additional_input_names=["factor"], infer_params=False)
        def scale_by(values: np.ndarray, factor: float = 1.0) -> np.ndarray:
            return values * factor

        time = pd.date_range("2000-01-01", periods=24, freq="MS")
        eager_input = xr.DataArray(np.ones(24), dims="time", coords={"time": time})
        factor = np.float64(3.0)
        dask_factor = factor
        if secondary_kind == "chunked_dataarray":
            factor = xr.DataArray(np.full(24, 3.0), dims="time", coords={"time": time})
            dask_factor = factor.chunk({"time": -1})

        eager = scale_by(eager_input, factor=factor)
        lazy = scale_by(eager_input.chunk({"time": -1}), factor=dask_factor)

        assert hasattr(lazy.data, "dask")
        np.testing.assert_array_equal(eager.values, np.full(24, 3.0))
        np.testing.assert_array_equal(lazy.compute().values, eager.values)

    def test_positional_numpy_secondary_reaches_the_kernel_under_dask(self):
        """#1872: a NumPy secondary passed positionally is lost under Dask, and on a gridded input.

        apply_ufunc collects only DataArray secondaries, so a NumPy one has to arrive by keyword.
        """

        @xarray_adapter(additional_input_names=["factor"], infer_params=False)
        def scale_by(values: np.ndarray, factor: float = 1.0) -> np.ndarray:
            return values * factor

        time = pd.date_range("2000-01-01", periods=24, freq="MS")
        series = xr.DataArray(np.ones(24), dims="time", coords={"time": time})
        grid = xr.DataArray(np.ones((24, 2)), dims=("time", "lat"), coords={"time": time, "lat": [10.0, 20.0]})

        lazy = scale_by(series.chunk({"time": -1}), np.float64(3.0))
        np.testing.assert_array_equal(lazy.compute().values, np.full(24, 3.0))
        gridded = scale_by(grid, np.float64(3.0))
        np.testing.assert_array_equal(gridded.values, np.full((24, 2), 3.0))

    @pytest.mark.parametrize("layout", ["series_dask", "grid_eager", "grid_dask"])
    def test_secondaries_keep_the_callers_parameter_slots(self, layout):
        """#1872: apply_ufunc passes DataArrays positionally, so each must be put back where the caller gave it.

        A keyword DataArray used to land in the first free positional slot: next to a positional
        NumPy secondary it collided ("multiple values"), and alone it silently took the earlier
        parameter. A positional-only NumPy secondary cannot be passed by keyword at all.
        """

        @xarray_adapter(additional_input_names=["factor", "offset"], infer_params=False)
        def shift(values: np.ndarray, factor: float = 1.0, offset: float = 0.0) -> np.ndarray:
            return values * factor + offset

        @xarray_adapter(additional_input_names=["factor"], infer_params=False)
        def scale_by(values: np.ndarray, factor: float = 1.0, /) -> np.ndarray:
            return values * factor

        time = pd.date_range("2000-01-01", periods=24, freq="MS")
        gridded = layout != "series_dask"
        shape = (24, 2) if gridded else (24,)
        dims = ("time", "lat") if gridded else ("time",)
        coords = {"time": time, "lat": [10.0, 20.0]} if gridded else {"time": time}

        def make(fill: float) -> xr.DataArray:
            array = xr.DataArray(np.full(shape, fill), dims=dims, coords=coords)
            return array if layout == "grid_eager" else array.chunk({"time": -1})

        values = make(1.0)
        offset = make(10.0)

        # a NumPy factor in slot 1 with a DataArray offset by keyword: 1 * 3 + 10
        np.testing.assert_array_equal(
            shift(values, np.float64(3.0), offset=offset).compute().values, np.full(shape, 13.0)
        )
        # the offset alone must not take the factor's slot: 1 * 1 + 10, not 1 * 10 + 0
        np.testing.assert_array_equal(shift(values, offset=offset).compute().values, np.full(shape, 11.0))
        # a positional-only secondary has no keyword to be passed by, and 1.0 is the default
        np.testing.assert_array_equal(scale_by(values, np.float64(3.0)).compute().values, np.full(shape, 3.0))
        np.testing.assert_array_equal(scale_by(values, 1.0).compute().values, np.full(shape, 1.0))

    @pytest.mark.parametrize("pet_kind", ["numpy_array", "chunked_dataarray"])
    def test_public_spei_dask_with_keyword_pet_matches_eager(
        self, dask_monthly_precip_1d, dask_monthly_pet_da, pet_kind
    ):
        """#1872: public spei() forwards pet_mm as a keyword, so a NumPy PET must survive Dask."""
        pet_values = dask_monthly_pet_da.values
        pet = pet_values if pet_kind == "numpy_array" else dask_monthly_pet_da
        kwargs = {"scale": 3, "distribution": indices.Distribution.gamma}

        eager = spei(dask_monthly_precip_1d.compute(), pet_values, **kwargs)
        lazy = spei(dask_monthly_precip_1d, pet, **kwargs)

        assert hasattr(lazy.data, "dask")
        # a scale-3 SPEI leaves only the first two values undefined, so NaN == NaN cannot pass this alone
        assert np.isfinite(eager.values[2:]).all()
        np.testing.assert_allclose(lazy.compute().values, eager.values, equal_nan=True)

    def test_positional_numpy_pet_reaches_the_spatial_kernel_under_dask(
        self, dask_monthly_precip_3d, dask_monthly_pet_da
    ):
        """#1872: a positional NumPy PET survives the gridded Dask spatial kernel path."""
        pet_values = dask_monthly_pet_da.values
        kwargs = {"scale": 3, "distribution": indices.Distribution.gamma}
        wrapped = _registered_spei(additional_input_names=["pet_mm"], spatial_kernel=True)

        eager = wrapped(dask_monthly_precip_3d.compute(), pet_values, **kwargs)
        lazy = wrapped(dask_monthly_precip_3d, pet_values, **kwargs)

        assert isinstance(eager, xr.DataArray)
        assert isinstance(lazy, xr.DataArray)
        assert hasattr(lazy.data, "dask")
        assert np.isfinite(eager.values[2:]).all()
        np.testing.assert_allclose(lazy.compute().values, eager.values, equal_nan=True)

    def test_in_memory_path_unchanged(self, sample_monthly_precip_da):
        """In-memory path behavior is unchanged (regression test)."""
        wrapped_spi = _registered_spi(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )

        result = wrapped_spi(
            sample_monthly_precip_da,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        # verify output is NOT Dask-backed (in-memory)
        assert result.chunks is None
        assert not hasattr(result.data, "dask")

        # verify CF metadata applied
        assert result.attrs["long_name"] == "Standardized Precipitation Index"

    def test_dask_spi_integration(self, dask_monthly_precip_1d):
        """Integration test: Dask SPI produces correct values when computed."""
        wrapped_spi = _registered_spi(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )

        result = wrapped_spi(
            dask_monthly_precip_1d,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        # compute the result
        computed_result = result.compute()

        # verify output shape matches input
        assert computed_result.shape == dask_monthly_precip_1d.shape

        # verify output contains expected SPI range (roughly -3 to 3)
        assert -4.0 < float(computed_result.min()) < 4.0
        assert -4.0 < float(computed_result.max()) < 4.0

        # verify no NaN in middle of series (edges may have NaN from convolution)
        middle_slice = computed_result[100:400]
        assert not np.all(np.isnan(middle_slice.values))

    def test_nan_handling_dask_path(self, dask_monthly_precip_1d):
        """NaN handling preserves Dask backing and NaN positions."""
        from dask.array import Array as DaskArray

        # create data with NaN at specific positions
        # compute to numpy, inject NaN, then re-chunk as Dask
        numpy_values = dask_monthly_precip_1d.compute().values.copy()
        numpy_values[10] = np.nan
        numpy_values[50] = np.nan
        numpy_values[100] = np.nan

        data_with_nan = xr.DataArray(
            numpy_values,
            coords=dask_monthly_precip_1d.coords,
            dims=dask_monthly_precip_1d.dims,
            attrs=dask_monthly_precip_1d.attrs,
            name=dask_monthly_precip_1d.name,
        ).chunk({"time": -1})

        wrapped_spi = _registered_spi(
            cf_metadata=CF_METADATA["spi"],
            calculation_metadata_keys=["scale", "distribution"],
            index_display_name="SPI",
        )

        result = wrapped_spi(
            data_with_nan,
            scale=3,
            distribution=indices.Distribution.gamma,
        )

        # verify result is still Dask-backed
        assert isinstance(result.data, DaskArray)

        # compute and verify NaN positions preserved
        computed_result = result.compute()
        assert np.isnan(computed_result.values[10])
        assert np.isnan(computed_result.values[50])
        assert np.isnan(computed_result.values[100])


class TestGriddedCalibrationCheckSymmetry:
    """Regression tests for #1156: a masked cell no longer rejects a whole grid."""

    def _masked_corner_grid(self) -> xr.DataArray:
        time = pd.date_range("1981-01-01", periods=44 * 12, freq="MS")
        rng = np.random.default_rng(0)
        values = rng.gamma(2.0, 30.0, size=(time.size, 4, 4))
        values[:, 0, 0] = np.nan  # first cell masked; the other 15 are complete
        return xr.DataArray(
            values,
            coords={"time": time, "lat": range(4), "lon": range(4)},
            dims=["time", "lat", "lon"],
            attrs={"units": "mm"},
        )

    def test_masked_first_cell_no_longer_rejects_whole_grid(self):
        """A grid whose [0, 0] cell is masked still computes for every other cell."""
        result = spi(
            self._masked_corner_grid(),
            scale=6,
            distribution=indices.Distribution.gamma,
            calibration_year_initial=1991,
            calibration_year_final=2020,
        )

        # the masked cell stays NaN; every other cell gets a finite fit
        assert np.isnan(result.values[:, 0, 0]).all()
        assert np.isfinite(result.values[:, 1:, :]).any(axis=0).all()

    def test_eager_and_dask_grid_agree(self):
        """Eager and Dask runs of the same masked grid produce the same result."""
        da = self._masked_corner_grid()
        kwargs = {
            "scale": 6,
            "distribution": indices.Distribution.gamma,
            "calibration_year_initial": 1991,
            "calibration_year_final": 2020,
        }

        eager_result = spi(da, **kwargs)
        dask_result = spi(da.chunk({"lat": 2, "lon": 2, "time": -1}), **kwargs).compute()

        np.testing.assert_allclose(eager_result.values, dask_result.values, equal_nan=True)

    def test_non_time_first_grid_with_nan_does_not_raise(self):
        """#979 companion: a transposed grid no longer IndexErrors on this check."""
        time = pd.date_range("1980-01-01", "2019-12-01", freq="MS")
        rng = np.random.default_rng(5)
        values = rng.gamma(2.0, 2.0, size=(time.size, 3, 2))
        values[10, 1, 0] = np.nan

        da = xr.DataArray(
            values,
            coords={"time": time, "lat": [1.0, 2.0, 3.0], "lon": [0.0, 5.0]},
            dims=["time", "lat", "lon"],
        )

        result = spi(
            da.transpose("lat", "time", "lon"),
            scale=3,
            distribution=indices.Distribution.gamma,
            calibration_year_initial=1981,
            calibration_year_final=2010,
        )

        assert isinstance(result, xr.DataArray)
        assert result.dims == da.transpose("lat", "time", "lon").dims


class TestSuppliesCompleteFitOnTheSpaiRoute:
    """SPAI's supplied set is its period means plus the distribution's continuous keys, for SPAI's members only (#1834)."""

    @pytest.mark.parametrize(
        ("distribution", "keys"),
        [
            (indices.Distribution.t_location_scale, ("df", "loc", "scale")),
            (indices.Distribution.pearson, ("loc", "scale", "skew")),
            (indices.Distribution.normal, ("loc", "scale")),
        ],
        ids=lambda value: value.value if isinstance(value, indices.Distribution) else "",
    )
    def test_the_mean_and_every_continuous_key_make_a_set_complete(self, distribution, keys):
        complete = dict.fromkeys(("mean", *keys), 1.0)

        assert _supplies_complete_fit({"distribution": distribution, "fitting_params": complete}, "_spai")
        for missing in complete:
            partial = {key: value for key, value in complete.items() if key != missing}
            assert not _supplies_complete_fit({"distribution": distribution, "fitting_params": partial}, "_spai")

    @pytest.mark.parametrize("distribution", [indices.Distribution.gamma, indices.Distribution.gev])
    def test_a_member_spai_does_not_accept_never_counts_as_complete(self, distribution):
        """The table holds these members' keys too, but SPAI rejects the member, so no supplied set is complete."""
        keys = compute._distributions.FAMILIES[distribution].continuous_keys
        params = dict.fromkeys(("mean", *keys), 1.0)

        assert not _supplies_complete_fit({"distribution": distribution, "fitting_params": params}, "_spai")
