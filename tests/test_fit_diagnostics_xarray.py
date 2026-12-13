"""Tests for the xarray/Dask fit-diagnostics surface.

The diagnostics are an audit view of a fitted distribution, so the tests here
pin parity with :func:`climate_indices.drought.indices.fit_diagnostics`, the calendar
dimension naming, distribution fallback reporting, rejection paths, Dask
laziness, and a NetCDF round-trip.
"""

from __future__ import annotations

import unittest.mock

import numpy as np
import pandas as pd
import pytest
import scipy.stats
import xarray as xr

from climate_indices import _distributions, compute, fit_diagnostics, utils
from climate_indices.compute import FitDiagnostics, Periodicity
from climate_indices.drought import indices
from climate_indices.drought.indices import Distribution
from climate_indices.exceptions import CoordinateValidationError, InsufficientDataError

_CALIBRATION_START_YEAR = 1981
_CALIBRATION_END_YEAR = 2010
_MONTHLY_YEARS = 40
_MONTHLY_SERIES = np.arange(1.0, (_MONTHLY_YEARS * 12) + 1.0).reshape(_MONTHLY_YEARS, 12)
_GRID_SERIES = np.arange(1.0, (_MONTHLY_YEARS * 12 * 6) + 1.0).reshape(_MONTHLY_YEARS * 12, 2, 3)


def _monthly_series_da() -> xr.DataArray:
    """A single monthly series as a 1-D DataArray, positive so both fits succeed."""
    time = pd.date_range("1981-01-01", periods=_MONTHLY_SERIES.size, freq="MS")
    return xr.DataArray(
        _MONTHLY_SERIES.flatten(),
        coords={"time": time},
        dims=["time"],
        attrs={"units": "mm"},
    )


def _monthly_grid_da(values: np.ndarray | None = None) -> xr.DataArray:
    """A time-major monthly grid as a 3-D DataArray."""
    time = pd.date_range("1981-01-01", periods=_GRID_SERIES.shape[0], freq="MS")
    return xr.DataArray(
        _GRID_SERIES if values is None else values,
        coords={"time": time, "lat": [35.0, 40.0], "lon": [-100.0, -95.0, -90.0]},
        dims=["time", "lat", "lon"],
        attrs={"units": "mm"},
    )


def _expected_array(diagnostics: FitDiagnostics, name: str) -> np.ndarray:
    """Read a variable from a NumPy FitDiagnostics, parameter dict first."""
    if name in diagnostics.parameters:
        return diagnostics.parameters[name]
    return getattr(diagnostics, name)


@pytest.mark.parametrize("aggregation", ["sum", "mean"])
def test_numpy_input_returns_fit_diagnostics(aggregation: compute.Aggregation) -> None:
    """The NumPy passthrough preserves aggregation and returns the core diagnostics."""
    result = fit_diagnostics(
        _MONTHLY_SERIES,
        3,
        Distribution.gamma,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_END_YEAR,
        Periodicity.monthly,
        aggregation=aggregation,
    )
    expected = indices.fit_diagnostics(
        _MONTHLY_SERIES,
        3,
        Distribution.gamma,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_END_YEAR,
        Periodicity.monthly,
        aggregation=aggregation,
    )

    assert isinstance(result, FitDiagnostics)
    assert set(result.parameters) == {"alpha", "beta", "prob_zero"}
    np.testing.assert_array_equal(result.parameters["alpha"], expected.parameters["alpha"])
    np.testing.assert_array_equal(result.parameters["beta"], expected.parameters["beta"])
    np.testing.assert_array_equal(result.ks_p_value, expected.ks_p_value)


@pytest.mark.parametrize("aggregation", ["sum", "mean"])
def test_xarray_aggregation_matches_numpy(aggregation: compute.Aggregation) -> None:
    """The xarray arm reports the aggregation behind the fit and matches the NumPy one."""
    result = fit_diagnostics(
        _monthly_series_da(),
        3,
        Distribution.gamma,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
        aggregation=aggregation,
    )
    expected = indices.fit_diagnostics(
        _MONTHLY_SERIES,
        3,
        Distribution.gamma,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_END_YEAR,
        Periodicity.monthly,
        aggregation=aggregation,
    )

    assert result["alpha"].attrs["aggregation"] == aggregation
    np.testing.assert_array_equal(result["alpha"].values, expected.parameters["alpha"])


def test_xarray_aggregation_is_validated() -> None:
    """An unknown aggregation is rejected before any block runs."""
    da = _monthly_series_da()

    with pytest.raises(ValueError, match="aggregation"):
        fit_diagnostics(da, 3, Distribution.gamma, aggregation="median")  # type: ignore[arg-type]


@pytest.mark.parametrize("scale", [1, 3])
def test_monthly_series_matches_numpy(scale: int) -> None:
    """A 1-D xarray series yields the NumPy diagnostics over a ``month`` dimension."""
    result = fit_diagnostics(
        _monthly_series_da(),
        scale,
        Distribution.gamma,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
    )
    expected = indices.fit_diagnostics(
        _MONTHLY_SERIES,
        scale,
        Distribution.gamma,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_END_YEAR,
        Periodicity.monthly,
    )

    assert set(result.data_vars) == {
        "alpha",
        "beta",
        "prob_zero",
        "zero_mass",
        "n_valid",
        "ks_statistic",
        "ks_p_value",
        "distribution_used",
    }
    assert result["alpha"].dims == ("month",)
    np.testing.assert_array_equal(result["month"].values, np.arange(1, 13))
    for name in ("alpha", "beta", "prob_zero", "zero_mass", "n_valid", "ks_statistic", "ks_p_value"):
        np.testing.assert_allclose(result[name].values, _expected_array(expected, name), equal_nan=True)
    assert result["distribution_used"].item() == "gamma"
    assert result["distribution_used"].dtype.kind in "US"
    assert result["distribution_used"].attrs["long_name"] == "Distribution used after any fall back"
    assert "units" not in result["distribution_used"].attrs
    assert result["alpha"].attrs["long_name"] == "Gamma shape parameter"
    assert result["alpha"].attrs["units"] == "1"
    assert result["alpha"].attrs["scale"] == scale
    assert result["alpha"].attrs["distribution"] == "gamma"
    assert result["alpha"].attrs["calibration_year_initial"] == _CALIBRATION_START_YEAR
    assert result["alpha"].attrs["references"]
    assert "history" in result["alpha"].attrs


def test_monthly_series_infers_temporal_parameters() -> None:
    """Omitting the temporal parameters infers them, matching the explicit call."""
    chain = _monthly_series_da()
    explicit = fit_diagnostics(
        chain,
        1,
        Distribution.gamma,
        calibration_year_initial=1981,
        calibration_year_final=2020,
    )
    inferred = fit_diagnostics(chain, 1, Distribution.gamma)

    for name in ("alpha", "beta", "prob_zero", "n_valid", "ks_statistic", "ks_p_value"):
        np.testing.assert_array_equal(inferred[name].values, explicit[name].values)
    assert inferred["alpha"].attrs["data_start_year"] == 1981
    assert inferred["alpha"].attrs["calibration_year_final"] == 2020


@pytest.mark.parametrize("distribution", [Distribution.gamma, Distribution.pearson])
def test_grid_matches_numpy_block(distribution: Distribution) -> None:
    """A gridded xarray input matches the NumPy diagnostics on the folded block."""
    result = fit_diagnostics(
        _monthly_grid_da(),
        1,
        distribution,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
    )
    expected = indices.fit_diagnostics(
        _GRID_SERIES,
        1,
        distribution,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_END_YEAR,
        Periodicity.monthly,
        spatial_time_major=True,
    )

    cell_dims = ("lat", "lon")
    parameter_names = ("alpha", "beta") if distribution is Distribution.gamma else ("prob_zero", "loc", "scale", "skew")
    for name in (*parameter_names, "n_valid", "ks_statistic", "ks_p_value"):
        variable = result[name]
        assert variable.dims == ("month", *cell_dims)
        np.testing.assert_allclose(variable.values, _expected_array(expected, name), equal_nan=True)
    if distribution is Distribution.pearson:
        # the gamma parameter slots stay in the schema but do not apply here
        assert result["alpha"].isnull().all()
        assert result["beta"].isnull().all()
    else:
        assert "loc" not in result
    assert result["distribution_used"].dims == cell_dims
    assert set(np.unique(result["distribution_used"].values)) == {distribution.value}


@pytest.mark.parametrize("distribution", [Distribution.gamma, Distribution.pearson])
def test_two_dimensional_grid_matches_per_cell_numpy(distribution: Distribution) -> None:
    """A 2-D ``(time, cells)`` input fits each cell, matching per-cell NumPy."""
    values = np.arange(1.0, (_MONTHLY_SERIES.size * 2) + 1.0).reshape(_MONTHLY_SERIES.size, 2)
    time = pd.date_range("1981-01-01", periods=_MONTHLY_SERIES.size, freq="MS")
    result = fit_diagnostics(
        xr.DataArray(values, coords={"time": time, "station": ["a", "b"]}, dims=["time", "station"]),
        1,
        distribution,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
    )

    assert result["alpha"].dims == ("month", "station")
    for index in range(values.shape[1]):
        expected = indices.fit_diagnostics(
            values[:, index].copy(),
            1,
            distribution,
            _CALIBRATION_START_YEAR,
            _CALIBRATION_START_YEAR,
            _CALIBRATION_END_YEAR,
            Periodicity.monthly,
        )
        np.testing.assert_allclose(result["ks_statistic"].isel(station=index).values, expected.ks_statistic)
        assert result["distribution_used"].isel(station=index).item() == expected.distribution.value


def test_grid_with_one_degenerate_cell_matches_block_numpy() -> None:
    """A fit-failing cell keeps the block's distribution, matching the NumPy block."""
    values = _GRID_SERIES.copy()
    values[:, 0, 0] = 5.0
    result = fit_diagnostics(
        _monthly_grid_da(values),
        1,
        Distribution.pearson,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
    )
    expected = indices.fit_diagnostics(
        values,
        1,
        Distribution.pearson,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_END_YEAR,
        Periodicity.monthly,
        spatial_time_major=True,
    )

    # the block-level fall back is shared, so the degenerate cell does not become gamma
    assert set(np.unique(result["distribution_used"].values)) == {"pearson"}
    np.testing.assert_allclose(result["loc"].values, expected.parameters["loc"], equal_nan=True)
    assert result["ks_statistic"].isel(lat=0, lon=0).isnull().all()


def test_pearson_fallback_reports_the_gamma_fit_and_values() -> None:
    """A failed Pearson fit falls back to gamma, and the gamma values are the fit's."""
    with unittest.mock.patch(
        "climate_indices.compute.pearson_parameters",
        side_effect=compute.DistributionFittingError("Pearson fit failed", distribution_name="pearson3"),
    ):
        result = fit_diagnostics(
            _monthly_grid_da(),
            1,
            Distribution.pearson,
            calibration_year_initial=_CALIBRATION_START_YEAR,
            calibration_year_final=_CALIBRATION_END_YEAR,
        )
    expected = indices.fit_diagnostics(
        _GRID_SERIES,
        1,
        Distribution.gamma,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_END_YEAR,
        Periodicity.monthly,
        spatial_time_major=True,
    )

    assert {
        "alpha",
        "beta",
        "prob_zero",
        "zero_mass",
        "n_valid",
        "ks_statistic",
        "ks_p_value",
        "distribution_used",
    } <= set(result.data_vars)
    assert result["alpha"].notnull().all()
    # a gamma fall back has no mass below zero, so its zero mass is the probability of zero
    np.testing.assert_array_equal(result["zero_mass"].values, result["prob_zero"].values)
    for name in ("alpha", "beta", "prob_zero", "zero_mass", "n_valid", "ks_statistic", "ks_p_value"):
        np.testing.assert_allclose(result[name].values, _expected_array(expected, name), equal_nan=True)
    for name in ("loc", "scale", "skew"):
        assert result[name].isnull().all()
    # the schema, units included, is fixed whichever family a block fell back to
    assert result["loc"].attrs["units"] == result["scale"].attrs["units"] == "mm"
    assert result["skew"].attrs["units"] == "1"
    assert set(np.unique(result["distribution_used"].values)) == {"gamma"}


def test_daily_input_uses_dayofyear_dimension() -> None:
    """Daily input gets a ``dayofyear`` dimension and the 366-day calendar positions."""
    total_years = 3
    days = pd.date_range("2001-01-01", periods=total_years * 365, freq="D")
    values = np.arange(1.0, len(days) + 1.0)
    result = fit_diagnostics(
        xr.DataArray(values, coords={"time": days}, dims=["time"]),
        1,
        Distribution.gamma,
        calibration_year_initial=2001,
        calibration_year_final=2003,
    )
    expected = indices.fit_diagnostics(
        utils.transform_to_366day(values, 2001, total_years),
        1,
        Distribution.gamma,
        2001,
        2001,
        2003,
        Periodicity.daily,
    )

    assert result["alpha"].dims == ("dayofyear",)
    np.testing.assert_array_equal(result["dayofyear"].values, np.arange(1, 367))
    np.testing.assert_allclose(result["alpha"].values, _expected_array(expected, "alpha"))


def test_partial_final_year_daily_matches_numpy() -> None:
    """A daily series with a partial final year uses the same padded calendar plan."""
    days = pd.date_range("1999-01-01", "2001-06-30", freq="D")
    values = np.arange(1.0, len(days) + 1.0)
    result = fit_diagnostics(
        xr.DataArray(values, coords={"time": days}, dims=["time"]),
        1,
        Distribution.gamma,
        calibration_year_initial=1999,
        calibration_year_final=2001,
    )
    expected = indices.fit_diagnostics(
        utils.transform_to_366day(values, 1999, 3),
        1,
        Distribution.gamma,
        1999,
        1999,
        2001,
        Periodicity.daily,
    )

    assert result["alpha"].dims == ("dayofyear",)
    np.testing.assert_allclose(result["alpha"].values, _expected_array(expected, "alpha"))


def test_dataset_variables_cover_the_numpy_diagnostics_contract() -> None:
    """Every NumPy diagnostics field and fitted-parameter key is present in the Dataset."""
    for distribution in (Distribution.gamma, Distribution.pearson):
        probe = indices.fit_diagnostics(
            _MONTHLY_SERIES,
            1,
            distribution,
            _CALIBRATION_START_YEAR,
            _CALIBRATION_START_YEAR,
            _CALIBRATION_END_YEAR,
            Periodicity.monthly,
        )
        result = fit_diagnostics(
            _monthly_series_da(),
            1,
            distribution,
            calibration_year_initial=_CALIBRATION_START_YEAR,
            calibration_year_final=_CALIBRATION_END_YEAR,
        )

        assert {"prob_zero", "zero_mass", "n_valid", "ks_statistic", "ks_p_value"} <= set(result.data_vars)
        assert set(probe.parameters) <= set(result.data_vars)


def test_supplied_fitting_params_reproduce_the_fit() -> None:
    """A prior fit's parameters reproduce the same diagnostics and are recorded."""
    chain = _monthly_series_da()
    first = fit_diagnostics(
        chain,
        3,
        Distribution.gamma,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
    )
    supplied = {name: first[name].values for name in ("alpha", "beta")}
    second = fit_diagnostics(
        chain,
        3,
        Distribution.gamma,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
        fitting_params=supplied,
    )

    np.testing.assert_array_equal(second["alpha"].values, first["alpha"].values)
    np.testing.assert_array_equal(second["ks_p_value"].values, first["ks_p_value"].values)
    assert second["alpha"].attrs["fitting_params"] == "dict(keys=alpha,beta)"
    assert "fitting_params" not in first["alpha"].attrs

    # a gridded block round-trips its cell-shaped parameters as well
    grid_first = fit_diagnostics(
        _monthly_grid_da(),
        1,
        Distribution.gamma,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
    )
    grid_second = fit_diagnostics(
        _monthly_grid_da(),
        1,
        Distribution.gamma,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
        fitting_params={name: grid_first[name].values for name in ("alpha", "beta")},
    )
    np.testing.assert_array_equal(grid_second["alpha"].values, grid_first["alpha"].values)


def test_rejects_cell_shaped_fitting_params_for_a_two_dimensional_input() -> None:
    """The per-cell 2-D path cannot slice cell-shaped parameters, so it says so early."""
    values = np.arange(1.0, (_MONTHLY_SERIES.size * 2) + 1.0).reshape(_MONTHLY_SERIES.size, 2)
    time = pd.date_range("1981-01-01", periods=_MONTHLY_SERIES.size, freq="MS")
    grid = xr.DataArray(values, coords={"time": time, "station": ["a", "b"]}, dims=["time", "station"])
    first = fit_diagnostics(
        grid,
        1,
        Distribution.gamma,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
    )

    with pytest.raises(ValueError, match="one value per calendar step"):
        fit_diagnostics(
            grid,
            1,
            Distribution.gamma,
            calibration_year_initial=_CALIBRATION_START_YEAR,
            calibration_year_final=_CALIBRATION_END_YEAR,
            fitting_params={name: first[name].values for name in ("alpha", "beta")},
        )


def test_cell_shaped_fitting_params_need_unsplit_dask_cell_dimensions() -> None:
    """Every Dask block receives the whole grid's parameters, so a split cell dimension fails early."""
    first = fit_diagnostics(
        _monthly_grid_da(),
        1,
        Distribution.gamma,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
    )
    supplied = {name: first[name].values for name in ("alpha", "beta")}

    split_grid = _monthly_grid_da().chunk({"time": -1, "lat": 1, "lon": 2})
    with pytest.raises(ValueError, match=r"single Dask chunk \(split: lat, lon\)"):
        fit_diagnostics(
            split_grid,
            1,
            Distribution.gamma,
            calibration_year_initial=_CALIBRATION_START_YEAR,
            calibration_year_final=_CALIBRATION_END_YEAR,
            fitting_params=supplied,
        )

    # cell dimensions held in one chunk keep the cell-shaped parameters working
    unsplit = fit_diagnostics(
        _monthly_grid_da().chunk({"time": -1, "lat": -1, "lon": -1}),
        1,
        Distribution.gamma,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
        fitting_params=supplied,
    )
    np.testing.assert_array_equal(unsplit["alpha"].compute().values, first["alpha"].values)


@pytest.mark.parametrize("distribution", [Distribution.gamma, Distribution.pearson])
def test_all_missing_input_reports_no_valid_sample(distribution: Distribution) -> None:
    """An all-NaN series yields a Dataset of missing diagnostics rather than an error."""
    chain = _monthly_series_da()
    missing = chain.where(chain.time.dt.year < 1900)
    result = fit_diagnostics(
        missing,
        1,
        distribution,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
    )

    assert (result["n_valid"] == 0).all()
    assert result["ks_statistic"].isnull().all()
    assert result["ks_p_value"].isnull().all()
    assert result["distribution_used"].item() == distribution.value


def test_scale_longer_than_the_series_is_rejected() -> None:
    """The adapter rejects a scale the series cannot support, as the NumPy core does."""
    series = _monthly_series_da()
    with pytest.raises(InsufficientDataError, match="Insufficient data for scale"):
        fit_diagnostics(
            series,
            1000,
            Distribution.gamma,
            calibration_year_initial=_CALIBRATION_START_YEAR,
            calibration_year_final=_CALIBRATION_END_YEAR,
        )


def test_rejects_monthly_input_that_does_not_begin_in_january() -> None:
    """Monthly input must begin in January, matching the index adapters."""
    time = pd.date_range("2000-03-01", periods=24, freq="MS")
    series = xr.DataArray(np.arange(1.0, 25.0), coords={"time": time}, dims=["time"])
    with pytest.raises(CoordinateValidationError, match="begin in January"):
        fit_diagnostics(
            series,
            1,
            Distribution.gamma,
        )


def test_rejects_daily_input_that_does_not_begin_on_january_first() -> None:
    """Daily input must begin on January 1, matching the index adapters."""
    time = pd.date_range("2000-01-02", periods=365, freq="D")
    series = xr.DataArray(np.arange(1.0, 366.0), coords={"time": time}, dims=["time"])
    with pytest.raises(CoordinateValidationError, match="begin on January 1"):
        fit_diagnostics(
            series,
            1,
            Distribution.gamma,
        )


def test_rejects_a_time_dimension_split_across_dask_chunks() -> None:
    """The time dimension must be a single chunk; rechunking is left to the caller."""
    chunked = _monthly_series_da().chunk({"time": 120})
    with pytest.raises(CoordinateValidationError, match="single chunk"):
        fit_diagnostics(
            chunked,
            1,
            Distribution.gamma,
        )


def test_dask_grid_stays_lazy_and_matches_numpy() -> None:
    """A chunked grid returns a lazy Dataset whose values match the NumPy block."""
    chunked = _monthly_grid_da().chunk({"time": -1, "lat": 1, "lon": 2})
    result = fit_diagnostics(
        chunked,
        1,
        Distribution.gamma,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
    )
    expected = indices.fit_diagnostics(
        _GRID_SERIES,
        1,
        Distribution.gamma,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_END_YEAR,
        Periodicity.monthly,
        spatial_time_major=True,
    )

    assert result["alpha"].chunks is not None
    np.testing.assert_allclose(result["alpha"].compute().values, _expected_array(expected, "alpha"))
    np.testing.assert_allclose(result["ks_p_value"].compute().values, expected.ks_p_value)


@pytest.mark.parametrize("distribution", [Distribution.gamma, Distribution.pearson])
def test_netcdf_round_trip(tmp_path, distribution: Distribution) -> None:
    """The Dataset, its calendar dimension, and its provenance survive a NetCDF write."""
    result = fit_diagnostics(
        _monthly_series_da(),
        1,
        distribution,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
    )
    path = tmp_path / "fit_diagnostics.nc"
    result.to_netcdf(path, engine="h5netcdf")

    with xr.open_dataset(path, engine="h5netcdf") as reopened:
        assert set(reopened.data_vars) == set(result.data_vars)
        np.testing.assert_array_equal(reopened["month"].values, np.arange(1, 13))
        for name in result.data_vars:
            if name == "distribution_used":
                np.testing.assert_array_equal(reopened[name].values, result[name].values)
            else:
                np.testing.assert_allclose(reopened[name].values, result[name].values, equal_nan=True)
        assert reopened["alpha"].attrs["long_name"] == "Gamma shape parameter"
        assert reopened["alpha"].attrs["units"] == "1"
        assert reopened["beta"].attrs["units"] == "mm"
        assert reopened["alpha"].attrs["distribution"] == distribution.value
        assert reopened["alpha"].attrs["calibration_year_initial"] == _CALIBRATION_START_YEAR
        assert "history" in reopened["alpha"].attrs


_DIMENSIONAL = {Distribution.gamma: ("beta",), Distribution.pearson: ("beta", "loc", "scale")}
_DIMENSIONLESS = {
    Distribution.gamma: ("alpha", "prob_zero"),
    Distribution.pearson: ("alpha", "skew", "prob_zero"),
}


@pytest.mark.parametrize("aggregation", ["sum", "mean"])
@pytest.mark.parametrize("distribution", [Distribution.gamma, Distribution.pearson])
def test_dimensional_parameters_carry_sample_units(distribution: Distribution, aggregation: str) -> None:
    """Scale and location parameters are in the sample's units; shape-like ones are dimensionless."""
    result = fit_diagnostics(
        _monthly_series_da(),
        3,
        distribution,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
        aggregation=aggregation,  # type: ignore[arg-type]
    )
    for name in _DIMENSIONAL[distribution]:
        assert result[name].attrs["units"] == "mm", name
    for name in _DIMENSIONLESS[distribution]:
        assert result[name].attrs["units"] == "1", name


@pytest.mark.parametrize("distribution", [Distribution.gamma, Distribution.pearson])
def test_dimensional_parameters_omit_unknown_units(distribution: Distribution) -> None:
    """Without input units a dimensional parameter has none, never ``"1"`` and never a guess."""
    values = _monthly_series_da()
    del values.attrs["units"]
    result = fit_diagnostics(
        values,
        3,
        distribution,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
    )
    for name in _DIMENSIONAL[distribution]:
        assert "units" not in result[name].attrs, name
    for name in _DIMENSIONLESS[distribution]:
        assert result[name].attrs["units"] == "1", name


def test_fitted_parameter_units_rule() -> None:
    """The shared rule: samples must agree on a known string for a dimensional parameter."""
    from climate_indices.xarray_adapter import _fitted_parameter_units

    mm = xr.DataArray([1.0], attrs={"units": "mm"})
    inch = xr.DataArray([1.0], attrs={"units": "in"})
    bare = xr.DataArray([1.0])
    assert _fitted_parameter_units("alpha", bare) == "1"
    assert _fitted_parameter_units("beta", mm) == "mm"
    assert _fitted_parameter_units("scale", mm, mm) == "mm"
    assert _fitted_parameter_units("loc", mm, inch) is None
    assert _fitted_parameter_units("loc", mm, bare) is None
    assert _fitted_parameter_units("beta", bare) is None
    # an empty string is a known units value; a non-string attribute is unknown, not an error
    assert _fitted_parameter_units("beta", xr.DataArray([1.0], attrs={"units": ""})) == ""
    assert _fitted_parameter_units("beta", xr.DataArray([1.0], attrs={"units": ["mm"]})) is None
    assert _fitted_parameter_units("beta", xr.DataArray([1.0], attrs={"units": np.array(["mm"])})) is None


@pytest.mark.parametrize("units", [["mm"], np.array(["mm", "in"])])
def test_non_string_units_are_unknown(units: object) -> None:
    """A non-string input ``units`` omits the dimensional parameters' units instead of raising."""
    values = _monthly_series_da()
    values.attrs["units"] = units
    result = fit_diagnostics(
        values,
        3,
        Distribution.gamma,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
    )
    assert "units" not in result["beta"].attrs
    assert result["alpha"].attrs["units"] == "1"


def test_empty_string_units_are_kept() -> None:
    """An input ``units`` of ``""`` is known, so the dimensional parameters keep it."""
    values = _monthly_series_da()
    values.attrs["units"] = ""
    result = fit_diagnostics(
        values,
        3,
        Distribution.gamma,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
    )
    assert result["beta"].attrs["units"] == ""


def _daily_da() -> xr.DataArray:
    days = pd.date_range("2001-01-01", periods=3 * 365, freq="D")
    return xr.DataArray(np.arange(1.0, len(days) + 1.0), coords={"time": days}, dims=["time"], attrs={"units": "mm"})


def _two_dimensional_da() -> xr.DataArray:
    """A (time, cell) input: the single-cell-axis legacy per-cell path."""
    values = _monthly_series_da()
    return xr.concat([values, values + 1.0], dim="cell").transpose("time", "cell")


@pytest.mark.parametrize(
    "build",
    [
        lambda: _monthly_grid_da(),
        lambda: _monthly_grid_da().chunk({"time": -1, "lat": 1, "lon": 2}),
        _two_dimensional_da,
        _daily_da,
    ],
    ids=["grid", "dask-grid", "time-cell", "daily"],
)
@pytest.mark.parametrize("has_units", [True, False])
def test_units_on_every_adapter_path(build, has_units: bool) -> None:
    """Units follow the same rule on the spatial, Dask, per-cell, and daily paths."""
    values = build()
    if not has_units:
        del values.attrs["units"]
    daily = "time" in values.dims and values.sizes["time"] == 3 * 365
    result = fit_diagnostics(
        values,
        1,
        Distribution.gamma,
        calibration_year_initial=2001 if daily else _CALIBRATION_START_YEAR,
        calibration_year_final=2003 if daily else _CALIBRATION_END_YEAR,
    )
    if has_units:
        assert result["beta"].attrs["units"] == "mm"
    else:
        assert "units" not in result["beta"].attrs
    for name in ("alpha", "prob_zero", "n_valid", "ks_statistic", "ks_p_value"):
        assert result[name].attrs["units"] == "1", name


# ---- the zero mass of a Pearson Type III fit with support below zero (#1773) -------------------------------

# skew 1 starts the support at loc - 2 * scale = -15, so a third of the fitted law lies below zero
_BELOW_ZERO_PARAMETERS = {"loc": 5.0, "scale": 10.0, "skew": 1.0}
_F_ZERO = float(scipy.stats.pearson3.cdf(0.0, 1.0, loc=5.0, scale=10.0))


def _zero_inflated_years() -> np.ndarray:
    """The monthly record with every fourth year all zeros: a quarter of each calendar step is an exact zero."""
    series = _MONTHLY_SERIES.copy()
    series[::4] = 0.0
    return series


def _below_zero_fit() -> dict[str, np.ndarray]:
    return {
        "prob_zero": np.full(12, 0.25),
        **{name: np.full(12, value) for name, value in _BELOW_ZERO_PARAMETERS.items()},
    }


def _pearson_diagnostics(fitting_params: dict[str, np.ndarray] | None = None) -> FitDiagnostics:
    return indices.fit_diagnostics(
        _zero_inflated_years(),
        1,
        Distribution.pearson,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_END_YEAR,
        Periodicity.monthly,
        fitting_params,
    )


def test_pearson_zero_mass_adds_the_fitted_mass_below_zero_to_the_probability_of_zero() -> None:
    assert _F_ZERO > 0.3
    result = _pearson_diagnostics(_below_zero_fit())

    np.testing.assert_allclose(result.zero_mass, 0.25 + 0.75 * _F_ZERO, rtol=1e-14)
    # prob_zero stays the share of exact zeros
    np.testing.assert_array_equal(result.prob_zero, 0.25)


def test_zero_mass_is_the_probability_the_transform_scores_a_zero_at() -> None:
    result = _pearson_diagnostics(_below_zero_fit())
    probabilities = indices.spi(
        _zero_inflated_years().reshape(-1),
        1,
        Distribution.pearson,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_END_YEAR,
        Periodicity.monthly,
        fitting_params=result.parameters,
        output_scale="probability",
    )
    marked = probabilities.reshape(_MONTHLY_YEARS, 12)[_zero_inflated_years() == 0.0].reshape(-1, 12)
    assert marked.shape[0] == _MONTHLY_YEARS // 4
    np.testing.assert_allclose(marked, np.broadcast_to(result.zero_mass, marked.shape), atol=1e-14)


def test_gamma_zero_mass_is_the_probability_of_zero() -> None:
    result = indices.fit_diagnostics(
        _zero_inflated_years(),
        1,
        Distribution.gamma,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_END_YEAR,
        Periodicity.monthly,
    )
    assert (result.prob_zero > 0).all()
    np.testing.assert_array_equal(result.zero_mass, result.prob_zero)


@pytest.mark.parametrize("fitting_params", [None, _below_zero_fit()], ids=["gamma", "pearson"])
def test_a_construction_without_zero_mass_derives_it(fitting_params: dict[str, np.ndarray] | None) -> None:
    # FitDiagnostics predates zero_mass: its seven original fields, positional or by keyword, still construct it
    distribution = Distribution.gamma if fitting_params is None else Distribution.pearson
    original = indices.fit_diagnostics(
        _zero_inflated_years(),
        1,
        distribution,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_END_YEAR,
        Periodicity.monthly,
        fitting_params,
    )
    fields = [
        original.distribution,
        original.parameters,
        original.prob_zero,
        original.n_valid,
        original.ks_statistic,
        original.ks_p_value,
        original.fell_back_to_gamma,
    ]
    rebuilt = FitDiagnostics(*fields)

    np.testing.assert_array_equal(rebuilt.zero_mass, original.zero_mass)
    assert rebuilt.zero_mass is not rebuilt.prob_zero
    # a supplied zero_mass is kept as given
    supplied = np.full(12, 0.5)
    assert FitDiagnostics(*fields, zero_mass=supplied).zero_mass is supplied


def test_pearson_zero_mass_is_the_probability_of_zero_without_a_usable_fit() -> None:
    parameters = _below_zero_fit()
    parameters["skew"][3] = np.nan
    parameters["scale"][5] = 0.0
    zero_mass = _distributions.pearson.zero_mass(parameters)
    expected = np.full(12, 0.25 + 0.75 * _F_ZERO)
    expected[[3, 5]] = 0.25
    np.testing.assert_allclose(zero_mass, expected, rtol=1e-14)


def test_pearson_zero_mass_does_not_pass_one() -> None:
    # F(0) = 1 (the support ends below zero): a float32 probability of zero rounds the sum past 1 unless it is held
    p0 = np.random.default_rng(1773).uniform(size=1000).astype(np.float32)
    loc, scale, skew = np.full(p0.shape, -5.0), np.full(p0.shape, 1.0), np.full(p0.shape, -1.0)
    unclamped = p0 + (1.0 - p0) * np.ones(p0.shape)  # the CDF is float64, so the sum is
    assert (unclamped > 1.0).any()  # the input does overshoot, so the clamp is what is under test
    zero_mass = _distributions.pearson.zero_mass({"prob_zero": p0, "loc": loc, "scale": scale, "skew": skew})
    assert (zero_mass <= 1.0).all()
    np.testing.assert_allclose(zero_mass, 1.0, atol=1e-7)


def test_pearson_zero_mass_is_the_probability_of_zero_for_a_non_finite_fit() -> None:
    # the transform scores a zero at p0 alone where a parameter is not finite, as it does without a usable fit
    p0 = np.full(3, 0.3)
    zero_mass = _distributions.pearson.zero_mass(
        {
            "prob_zero": p0,
            "loc": np.array([5.0, 5.0, np.nan]),
            "scale": np.array([np.inf, 10.0, 10.0]),
            "skew": np.array([1.0, np.inf, 1.0]),
        }
    )
    np.testing.assert_array_equal(zero_mass, p0)


def test_zero_mass_variable_matches_numpy_and_is_described() -> None:
    series = _zero_inflated_years()
    time = pd.date_range("1981-01-01", periods=series.size, freq="MS")
    data = xr.DataArray(series.reshape(-1), coords={"time": time}, dims=["time"], attrs={"units": "mm"})
    parameters = _below_zero_fit()

    result = fit_diagnostics(
        data,
        1,
        Distribution.pearson,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
        fitting_params=parameters,
    )

    expected = _pearson_diagnostics(parameters)
    assert result["zero_mass"].dims == ("month",)
    np.testing.assert_allclose(result["zero_mass"].values, expected.zero_mass, rtol=1e-14)
    assert result["zero_mass"].attrs["units"] == "1"
    assert "below zero" in result["zero_mass"].attrs["description"]
