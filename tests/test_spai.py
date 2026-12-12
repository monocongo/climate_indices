"""Contract tests for SPAI, the Standardized Precipitation Anomaly Index (#1480).

These are regression and property tests only: no independent SPAI reference dataset
is committed (see VALIDATION.md).
"""

from __future__ import annotations

import contextlib
import logging
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import scipy.stats
import xarray as xr

import climate_indices
from climate_indices import compute, lmoments
from climate_indices._distributions import t_location_scale
from climate_indices.drought import indices
from climate_indices.exceptions import BetaFeatureWarning, InsufficientDataError, InvalidArgumentError
from tests import conftest

pytestmark = pytest.mark.filterwarnings("ignore::climate_indices.exceptions.BetaFeatureWarning")

MONTHLY = compute.Periodicity.monthly
T = indices.Distribution.t_location_scale
PEARSON = indices.Distribution.pearson
NORMAL = indices.Distribution.normal
SPAI_DISTRIBUTIONS = (T, PEARSON, NORMAL)

START, CALIBRATION_START, CALIBRATION_END, YEARS = 1961, 1961, 2010, 60
CALIBRATION_STEPS = (CALIBRATION_END - CALIBRATION_START + 1) * 12

# a monsoon-like climatology: a June-September wet season whose spread is about twenty
# times the dry season's
SEASONAL_MEAN = np.array([10, 8, 12, 20, 60, 180, 260, 240, 170, 60, 20, 12], dtype=float)
SEASONAL_SPREAD = np.array([4, 3, 5, 8, 20, 60, 90, 80, 60, 20, 8, 5], dtype=float)


def _seasonal(seed: int = 0, years: int = YEARS) -> np.ndarray:
    """Monthly precipitation with heavy-tailed noise around a strongly seasonal climatology."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_t(8, size=(years, 12))
    return np.clip(SEASONAL_MEAN + SEASONAL_SPREAD * noise, 0.0, None).ravel()


def _spai(values: np.ndarray, distribution: indices.Distribution = T, scale: int = 1, **kwargs: Any) -> np.ndarray:
    return indices.spai(values, scale, distribution, START, CALIBRATION_START, CALIBRATION_END, MONTHLY, **kwargs)


@pytest.fixture
def seasonal() -> np.ndarray:
    return _seasonal()


@pytest.mark.parametrize("seed", range(3))
def test_reference_fit_is_near_standard_normal_over_the_calibration_period(seed: int) -> None:
    """The t location-scale reference fit: |mean| <= 0.05 and |sd - 1| <= 0.05.

    Five seeds of this series measured |mean| <= 0.015 and |sd - 1| <= 0.006. The bound
    holds for the reference fit only, and only over the pooled window. The pooled anomaly
    is a scale mixture, so the lighter-tailed Pearson and normal fits reach the +/-3.09
    clip on wet-season values. No calendar period is promised a unit variance either.
    """
    calibration = _spai(_seasonal(seed))[:CALIBRATION_STEPS]

    assert np.isfinite(calibration).all()
    assert abs(calibration.mean()) <= 0.05
    assert abs(calibration.std(ddof=1) - 1.0) <= 0.05


@pytest.mark.parametrize("distribution", SPAI_DISTRIBUTIONS, ids=lambda d: d.name)
def test_calibration_period_is_finite(distribution: indices.Distribution) -> None:
    calibration = _spai(_seasonal(), distribution)[:CALIBRATION_STEPS]

    assert np.isfinite(calibration).all()


@pytest.mark.parametrize("distribution", SPAI_DISTRIBUTIONS, ids=lambda d: d.name)
def test_monotone_in_precipitation_within_each_calendar_period(
    seasonal: np.ndarray, distribution: indices.Distribution
) -> None:
    result = _spai(seasonal, distribution).reshape(YEARS, 12)
    precipitation = seasonal.reshape(YEARS, 12)

    for month in range(12):
        order = np.argsort(precipitation[:, month], kind="stable")
        assert (np.diff(result[order, month]) >= 0.0).all(), f"month {month + 1}"


def test_wet_and_dry_seasons_share_one_pooled_anomaly(seasonal: np.ndarray) -> None:
    """The same anomaly value scores the same in the dry and the wet season."""
    precipitation = seasonal.reshape(YEARS, 12)
    calibration = precipitation[: CALIBRATION_END - CALIBRATION_START + 1]
    anomaly = precipitation - calibration.mean(axis=0)
    result = _spai(seasonal, NORMAL).reshape(YEARS, 12)

    # under the normal fit SPAI is one linear map of the anomaly for every month
    unclipped = np.abs(result) < 3.09
    slope, intercept = np.polyfit(anomaly[unclipped], result[unclipped], 1)
    np.testing.assert_allclose(result[unclipped], slope * anomaly[unclipped] + intercept, atol=1e-10)


def test_missing_value_propagates_through_its_windows(seasonal: np.ndarray) -> None:
    values = seasonal.copy()
    values[400] = np.nan

    result = _spai(values, scale=3)

    assert np.isnan(result[400:403]).all()
    assert np.isfinite(result[2:400]).all()
    assert np.isfinite(result[403:]).all()


def test_scale_three_leaves_the_first_two_values_missing(seasonal: np.ndarray) -> None:
    result = _spai(seasonal, scale=3)

    assert np.isnan(result[:2]).all()
    assert np.isfinite(result[2:]).all()


@pytest.mark.parametrize("distribution", SPAI_DISTRIBUTIONS, ids=lambda d: d.name)
def test_constant_calendar_period_is_a_constant_not_missing(
    seasonal: np.ndarray, distribution: indices.Distribution
) -> None:
    """A January that never rains has zero anomaly every year, so its SPAI is constant."""
    values = seasonal.copy().reshape(YEARS, 12)
    values[:, 0] = 0.0

    result = _spai(values.ravel(), distribution).reshape(YEARS, 12)

    assert np.isfinite(result).all()
    assert len(np.unique(result[:, 0])) == 1


@pytest.mark.parametrize("distribution", SPAI_DISTRIBUTIONS, ids=lambda d: d.name)
def test_cell_with_no_pooled_spread_is_missing_without_a_warning(
    distribution: indices.Distribution, caplog: pytest.LogCaptureFixture
) -> None:
    """A cell that never rains has no anomaly spread to fit, so it is missing, quietly."""
    caplog.set_level(logging.WARNING)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = _spai(np.zeros(YEARS * 12), distribution)

    assert np.isnan(result).all()
    assert not [
        record.msg
        for record in caplog.records
        if isinstance(record.msg, dict) and record.msg.get("event") == "distribution_fallback"
    ]


def test_constant_cell_does_not_disturb_its_neighbours(seasonal: np.ndarray) -> None:
    block = np.stack([seasonal, np.zeros(YEARS * 12)], axis=1)[:, :, np.newaxis]

    result = _spai(block)

    assert np.isnan(result[:, 1, 0]).all()
    np.testing.assert_array_equal(result[:, 0, 0], _spai(seasonal))


def test_calendar_period_with_no_calibration_values_is_missing(seasonal: np.ndarray) -> None:
    """A January the Calibration Period never observes has no mean, so its SPAI is NaN."""
    values = seasonal.copy().reshape(YEARS, 12)
    values[: CALIBRATION_END - CALIBRATION_START + 1, 0] = np.nan

    result = _spai(values.ravel()).reshape(YEARS, 12)

    assert np.isnan(result[:, 0]).all()
    assert np.isfinite(result[:, 1:]).all()


@pytest.mark.parametrize("distribution", SPAI_DISTRIBUTIONS, ids=lambda d: d.name)
def test_data_outside_the_calibration_period_does_not_change_the_fit(
    seasonal: np.ndarray, distribution: indices.Distribution
) -> None:
    """Every output depends on the fit, so unchanged outputs mean unchanged parameters."""
    reference = _spai(seasonal, distribution)
    perturbed = seasonal.copy()
    perturbed[CALIBRATION_STEPS:] *= 3.0  # the ten years after the Calibration Period

    result = _spai(perturbed, distribution)

    np.testing.assert_array_equal(result[:CALIBRATION_STEPS], reference[:CALIBRATION_STEPS])
    assert not np.array_equal(result[CALIBRATION_STEPS:], reference[CALIBRATION_STEPS:])


def test_data_before_the_calibration_period_does_not_change_the_fit() -> None:
    values = _seasonal(years=YEARS)
    late_start = CALIBRATION_START + 5
    reference = indices.spai(values, 1, T, START, late_start, CALIBRATION_END, MONTHLY)
    perturbed = values.copy()
    perturbed[: 5 * 12] = 0.0

    result = indices.spai(perturbed, 1, T, START, late_start, CALIBRATION_END, MONTHLY)

    np.testing.assert_array_equal(result[5 * 12 :], reference[5 * 12 :])


def test_normal_reduces_to_the_pooled_anomaly() -> None:
    """An independent scipy computation on a small array."""
    rng = np.random.default_rng(7)
    precipitation = rng.gamma(2.0, 30.0, size=(6, 12))

    result = indices.spai(precipitation.ravel(), 1, NORMAL, 2000, 2000, 2005, MONTHLY)

    anomaly = precipitation - precipitation.mean(axis=0)
    loc, scale = scipy.stats.norm.fit(anomaly.ravel())
    expected = scipy.stats.norm.ppf(scipy.stats.norm.cdf(anomaly, loc, scale))
    np.testing.assert_allclose(result, np.clip(expected, -3.09, 3.09).ravel(), rtol=0, atol=1e-12)
    # with complete calibration data the pooled anomaly mean is exactly zero, and the
    # maximum-likelihood scale is its root-mean-square deviation
    assert loc == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(result, np.clip(anomaly / scale, -3.09, 3.09).ravel(), rtol=0, atol=1e-12)


@pytest.mark.parametrize(("distribution", "expected_sd"), [(PEARSON, 1.0361247971), (NORMAL, 0.8889721338)])
def test_wet_season_clips_both_tails(distribution: indices.Distribution, expected_sd: float) -> None:
    values = _seasonal(seed=3)
    shape = (-1, 12)
    probabilities = _spai(values, distribution, output_scale="probability")[:CALIBRATION_STEPS].reshape(shape)
    unclipped = scipy.stats.norm.ppf(probabilities)
    result = _spai(values, distribution)[:CALIBRATION_STEPS].reshape(shape)

    wet = unclipped[:, 5:9]  # June through September
    dry_tail, wet_tail = wet < -3.09, wet > 3.09
    assert dry_tail.any()
    assert wet_tail.any()
    np.testing.assert_array_equal(result[:, 5:9][dry_tail], -3.09)
    np.testing.assert_array_equal(result[:, 5:9][wet_tail], 3.09)
    np.testing.assert_allclose(result, np.clip(unclipped, -3.09, 3.09), rtol=0, atol=1e-12)

    assert np.isfinite(result).all()
    assert result.std(ddof=1) == pytest.approx(expected_sd, rel=0, abs=1e-9)


def test_t_location_scale_matches_scipy_maximum_likelihood(seasonal: np.ndarray) -> None:
    """Within 1e-3 of scipy's optimizer, with a likelihood no lower (measured 3e-6)."""
    precipitation = seasonal.reshape(YEARS, 12)
    calibration = precipitation[: CALIBRATION_END - CALIBRATION_START + 1]
    anomaly = precipitation - calibration.mean(axis=0)
    pooled = anomaly[: CALIBRATION_END - CALIBRATION_START + 1].ravel()
    df, loc, scale = scipy.stats.t.fit(pooled)
    expected = np.clip(scipy.stats.norm.ppf(scipy.stats.t.cdf(anomaly, df, loc, scale)), -3.09, 3.09).ravel()

    fitted = t_location_scale.fit_columns(np.asfortranarray(pooled[:, np.newaxis]))
    result = _spai(seasonal, T)

    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-3)
    ours = scipy.stats.t.logpdf(pooled, fitted["df"][0], fitted["loc"][0], fitted["scale"][0]).sum()
    assert ours >= scipy.stats.t.logpdf(pooled, df, loc, scale).sum() - 1e-9


def test_probability_and_bounded_scales_share_the_fit(seasonal: np.ndarray) -> None:
    normal_scale = _spai(seasonal)
    probability = _spai(seasonal, output_scale="probability")
    bounded = _spai(seasonal, output_scale="bounded")

    assert ((probability >= 0.0) & (probability <= 1.0)).all()
    np.testing.assert_allclose(bounded, 2.0 * probability - 1.0, rtol=0, atol=1e-15)
    unclipped = np.abs(normal_scale) < 3.09
    np.testing.assert_allclose(scipy.stats.norm.ppf(probability[unclipped]), normal_scale[unclipped], atol=1e-12)


def test_single_year_calibration_period_raises_insufficient_data(seasonal: np.ndarray) -> None:
    with pytest.raises(InsufficientDataError) as error:
        indices.spai(seasonal, 1, T, START, 2000, 2000, MONTHLY)
    assert error.value.required_count == 2


def test_scale_longer_than_the_series_raises_insufficient_data() -> None:
    with pytest.raises(InsufficientDataError):
        indices.spai(np.ones(10), 12, T, START, START, START, MONTHLY)


def test_cell_with_too_few_pooled_calibration_values_is_missing(seasonal: np.ndarray) -> None:
    block = np.stack([seasonal, seasonal], axis=1)[:, :, np.newaxis]
    block[: CALIBRATION_STEPS - 1, 1, 0] = np.nan  # one calibration value left in the cell

    result = _spai(block)

    assert np.isnan(result[:, 1, 0]).all()
    np.testing.assert_array_equal(result[:, 0, 0], _spai(seasonal))


def test_all_missing_input_returns_missing() -> None:
    result = _spai(np.full(YEARS * 12, np.nan))

    assert result.shape == (YEARS * 12,)
    assert np.isnan(result).all()


def test_daily_periodicity(seasonal: np.ndarray) -> None:
    rng = np.random.default_rng(3)
    daily = rng.gamma(0.8, 4.0, size=40 * 366)

    result = indices.spai(daily, 30, T, 1981, 1981, 2010, compute.Periodicity.daily)

    assert result.shape == daily.shape
    assert np.isnan(result[:29]).all()
    assert np.isfinite(result[29:]).all()


@pytest.mark.parametrize(
    "distribution",
    [
        indices.Distribution.gamma,
        indices.Distribution.loglogistic,
        indices.Distribution.gev,
        indices.Distribution.empirical,
    ],
    ids=lambda d: d.name,
)
def test_rejects_distributions_outside_the_pooled_anomaly_fit(
    seasonal: np.ndarray, distribution: indices.Distribution
) -> None:
    with pytest.raises(InvalidArgumentError) as error:
        _spai(seasonal, distribution)
    assert error.value.argument_name == "distribution"


@pytest.mark.parametrize(
    "distribution", [indices.Distribution.gamma, indices.Distribution.empirical], ids=lambda d: d.name
)
def test_spai_math_rejects_a_family_without_a_pooled_fit_and_cdf(distribution: indices.Distribution) -> None:
    with pytest.raises(ValueError, match="no pooled fit and CDF"):
        indices._spai_math(distribution)


def test_rejects_hourly_periodicity() -> None:
    with pytest.raises(InvalidArgumentError):
        indices.spai(np.ones(8784 * 2), 24, T, 2000, 2000, 2001, compute.Periodicity.hourly)


@pytest.mark.parametrize("distribution", [T, NORMAL], ids=lambda d: d.name)
def test_spi_spei_and_standardized_index_do_not_accept_the_spai_distributions(
    seasonal: np.ndarray, distribution: indices.Distribution
) -> None:
    calls: tuple[Callable[[], object], ...] = (
        lambda: indices.spi(seasonal, 1, distribution, START, CALIBRATION_START, CALIBRATION_END, MONTHLY),
        lambda: indices.spei(seasonal, seasonal, 1, distribution, MONTHLY, START, CALIBRATION_START, CALIBRATION_END),
        lambda: indices.standardized_index(
            seasonal, 1, distribution, START, CALIBRATION_START, CALIBRATION_END, MONTHLY
        ),
    )
    for call in calls:
        with pytest.raises(InvalidArgumentError, match="spai"):
            call()


def test_pearson_falls_back_to_normal_when_the_l_moments_are_invalid(
    seasonal: np.ndarray, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def invalid_fit(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        zeros = np.zeros(values.shape[1:])
        return zeros, zeros, zeros, np.zeros(values.shape[1:], dtype=bool)

    monkeypatch.setattr(lmoments, "fit_spatial", invalid_fit)
    caplog.set_level(logging.WARNING)

    result = _spai(seasonal, PEARSON)

    np.testing.assert_allclose(result, _spai(seasonal, NORMAL), rtol=0, atol=1e-12)
    fallbacks = [
        record.msg
        for record in caplog.records
        if isinstance(record.msg, dict) and record.msg.get("event") == "distribution_fallback"
    ]
    assert len(fallbacks) == 1
    assert fallbacks[0]["from_distribution"] == "pearson"
    assert fallbacks[0]["to_distribution"] == "normal"
    assert (fallbacks[0]["reason"], fallbacks[0]["context"]) == ("invalid L-moments", "SPAI computation")
    assert (fallbacks[0]["failure_count"], fallbacks[0]["total_count"]) == (1, 1)


def test_fitting_params_reproduce_the_fit(seasonal: np.ndarray) -> None:
    precipitation = seasonal.reshape(YEARS, 12)
    calibration = precipitation[: CALIBRATION_END - CALIBRATION_START + 1]
    mean = calibration.mean(axis=0)
    loc, scale = scipy.stats.norm.fit((calibration - mean).ravel())

    reused = _spai(seasonal, NORMAL, fitting_params={"mean": mean, "loc": loc, "scale": scale})

    np.testing.assert_allclose(reused, _spai(seasonal, NORMAL), rtol=0, atol=1e-12)


def test_incomplete_fitting_params_raise(seasonal: np.ndarray) -> None:
    with pytest.raises(InvalidArgumentError, match="df") as error:
        _spai(seasonal, T, fitting_params={"mean": np.ones(12), "loc": 0.0, "scale": 1.0})
    assert error.value.argument_name == "fitting_params"


def test_each_public_call_emits_one_beta_warning(seasonal: np.ndarray) -> None:
    data = xr.DataArray(
        np.stack([seasonal] * 4, axis=1).reshape(-1, 2, 2),
        dims=("time", "lat", "lon"),
        coords={"time": xr.date_range(f"{START}-01-01", periods=YEARS * 12, freq="MS")},
    ).chunk({"time": -1, "lat": 1})
    calls: tuple[Callable[[], object], ...] = (
        lambda: indices.spai(seasonal, 1, T, START, CALIBRATION_START, CALIBRATION_END, MONTHLY),
        lambda: climate_indices.spai(seasonal, 1, T, START, CALIBRATION_START, CALIBRATION_END, MONTHLY),
        lambda: climate_indices.spai(data, 1, T).compute(),
    )
    for call in calls:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call()
        assert [warning.category for warning in caught if warning.category is BetaFeatureWarning] == [
            BetaFeatureWarning
        ]


def _gridded(seasonal: np.ndarray) -> xr.DataArray:
    cells = np.stack([_seasonal(seed) for seed in range(6)], axis=1).reshape(-1, 2, 3)
    return xr.DataArray(
        cells,
        dims=("time", "lat", "lon"),
        coords={
            "time": xr.date_range(f"{START}-01-01", periods=YEARS * 12, freq="MS"),
            "lat": [10.0, 20.0],
            "lon": [70.0, 80.0, 90.0],
        },
    )


@pytest.mark.parametrize("distribution", SPAI_DISTRIBUTIONS, ids=lambda d: d.name)
@pytest.mark.parametrize("chunks", [None, {"time": -1, "lat": 1, "lon": 2}], ids=["eager", "dask"])
def test_numpy_and_xarray_paths_are_identical(
    seasonal: np.ndarray, distribution: indices.Distribution, chunks: dict[str, int] | None
) -> None:
    """Gridded, chunked, and per-cell computations give the same values exactly."""
    data = _gridded(seasonal)
    source = data if chunks is None else data.chunk(chunks)

    result = climate_indices.spai(
        source, 3, distribution, calibration_year_initial=CALIBRATION_START, calibration_year_final=CALIBRATION_END
    )

    expected = indices.spai(data.values, 3, distribution, START, CALIBRATION_START, CALIBRATION_END, MONTHLY)
    np.testing.assert_array_equal(result.values, expected)
    for lat in range(2):
        for lon in range(3):
            series = indices.spai(
                data.values[:, lat, lon], 3, distribution, START, CALIBRATION_START, CALIBRATION_END, MONTHLY
            )
            np.testing.assert_array_equal(expected[:, lat, lon], series)
    assert result.dims == data.dims
    assert result.attrs["long_name"] == "Standardized Precipitation Anomaly Index"
    assert result.attrs["distribution"] == distribution.name
    assert "Chanda" in result.attrs["references"]


@pytest.mark.parametrize(
    "output_scale, bounds", [("normal", (-3.09, 3.09)), ("probability", (0.0, 1.0)), ("bounded", (-1.0, 1.0))]
)
@pytest.mark.parametrize("route", ["series", "eager_grid", "dask_grid"])
def test_xarray_output_replaces_precipitation_ranges(
    seasonal: np.ndarray, output_scale: compute.OutputScale, bounds: tuple[float, float], route: str
) -> None:
    data = _gridded(seasonal)
    if route == "series":
        data = data.isel(lat=0, lon=0)
    elif route == "dask_grid":
        data = data.chunk({"time": -1, "lat": 1})
    input_attrs = {
        "valid_min": 0.0,
        "valid_max": 1000.0,
        "valid_range": [0.0, 1000.0],
        "actual_range": [0.0, 200.0],
        "source": "test precipitation",
    }
    data.attrs.update(input_attrs)

    result = climate_indices.spai(data, 1, NORMAL, output_scale=output_scale).compute()

    assert result.attrs["valid_min"] == bounds[0]
    assert result.attrs["valid_max"] == bounds[1]
    assert "valid_range" not in result.attrs
    assert "actual_range" not in result.attrs
    assert result.attrs["source"] == input_attrs["source"]
    assert data.attrs == input_attrs
    assert float(result.min()) >= bounds[0]
    assert float(result.max()) <= bounds[1]
    if output_scale != "probability":
        assert float(result.min()) < 0.0


@pytest.mark.parametrize("distribution", SPAI_DISTRIBUTIONS, ids=lambda d: d.name)
@pytest.mark.parametrize("route", ["series", "eager_grid", "dask_grid"])
def test_xarray_reused_parameters_preserve_calibration_years(
    seasonal: np.ndarray, distribution: indices.Distribution, route: str
) -> None:
    from climate_indices.provenance import read_provenance

    data = _gridded(seasonal)
    if route == "series":
        data = data.isel(lat=0, lon=0)
    elif route == "dask_grid":
        data = data.chunk({"time": -1, "lat": 1})
    parameters: dict[str, Any] = {"mean": SEASONAL_MEAN, "loc": 0.0, "scale": 50.0}
    if distribution == T:
        parameters["df"] = 8.0
    elif distribution == PEARSON:
        parameters["skew"] = 0.1

    result = climate_indices.spai(
        data,
        1,
        distribution,
        calibration_year_initial=1951,
        calibration_year_final=1990,
        fitting_params=parameters,
    ).compute()

    assert result.attrs["calibration_year_initial"] == 1951
    assert result.attrs["calibration_year_final"] == 1990
    record = read_provenance(result)
    assert record is not None
    assert record["parameters"]["calibration_year_initial"] == 1951
    assert record["parameters"]["calibration_year_final"] == 1990
    expected = indices.spai(data.values, 1, distribution, START, 1951, 1990, MONTHLY, fitting_params=parameters)
    np.testing.assert_array_equal(result.values, expected)


def test_xarray_new_fit_reports_effective_calibration_years(seasonal: np.ndarray) -> None:
    from climate_indices.provenance import read_provenance

    result = climate_indices.spai(
        _gridded(seasonal), 1, NORMAL, calibration_year_initial=1951, calibration_year_final=1990
    )

    assert result.attrs["calibration_year_initial"] == START
    assert result.attrs["calibration_year_final"] == START + YEARS - 1
    record = read_provenance(result)
    assert record is not None
    assert record["parameters"]["calibration_year_initial"] == START
    assert record["parameters"]["calibration_year_final"] == START + YEARS - 1


def test_xarray_series_matches_numpy_and_carries_the_probability_metadata(seasonal: np.ndarray) -> None:
    data = xr.DataArray(
        seasonal, dims="time", coords={"time": xr.date_range(f"{START}-01-01", periods=YEARS * 12, freq="MS")}
    )

    result = climate_indices.spai(
        data,
        1,
        T,
        calibration_year_initial=CALIBRATION_START,
        calibration_year_final=CALIBRATION_END,
        output_scale="probability",
    )

    np.testing.assert_array_equal(result.values, _spai(seasonal, output_scale="probability"))
    assert result.attrs["long_name"] == "Standardized Precipitation Anomaly Index probability"
    assert result.attrs["climate_indices_variant"] == "probability"


def test_all_missing_input_still_validates_fitting_params() -> None:
    missing = np.full(YEARS * 12, np.nan)

    with pytest.raises(InvalidArgumentError, match="df"):
        _spai(missing, T, fitting_params={"mean": np.ones(12), "loc": 0.0, "scale": 1.0})
    with pytest.raises(InvalidArgumentError, match="broadcast"):
        _spai(missing, NORMAL, fitting_params={"mean": np.ones(12), "loc": np.ones(3), "scale": 1.0})


@pytest.mark.parametrize("key,value", [("scale", 0.0), ("scale", -1.0), ("df", 0.0), ("df", -2.5)])
def test_nonpositive_fitting_params_are_rejected(seasonal: np.ndarray, key: str, value: float) -> None:
    parameters = {"mean": np.full(12, 2.0), "loc": 0.0, "scale": 1.0, "df": 5.0}
    parameters[key] = value

    with pytest.raises(InvalidArgumentError, match=key) as error:
        _spai(seasonal, T, fitting_params=parameters)
    assert error.value.argument_name == "fitting_params"


def test_nan_fitting_params_stay_available_for_missing_fits(seasonal: np.ndarray) -> None:
    parameters = {"mean": np.full(12, 2.0), "loc": 0.0, "scale": np.nan, "df": 5.0}

    result = _spai(seasonal, T, fitting_params=parameters)

    assert np.isnan(result).all()


def test_iteration_cap_logs_the_unconverged_cells(
    seasonal: np.ndarray, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(t_location_scale, "_T_FIT_MAX_ITERATIONS", 2)
    caplog.set_level(logging.WARNING)

    result = _spai(seasonal, T)

    assert not np.isnan(result).all()
    unconverged = [
        record.msg
        for record in caplog.records
        if isinstance(record.msg, dict) and record.msg.get("event") == "fit_not_converged"
    ]
    assert len(unconverged) == 1
    assert unconverged[0]["failure_count"] == 1
    assert unconverged[0]["total_count"] == 1
    assert (unconverged[0]["from_distribution"], unconverged[0]["reason"]) == ("t_location_scale", "iteration cap")
    assert unconverged[0]["context"] == "SPAI computation"


def test_spai_is_invariant_to_precipitation_units(seasonal: np.ndarray) -> None:
    """The ECME stopping test is unit-free, so a unit conversion cannot change the score."""
    millimetres = _spai(seasonal, T)
    inches = _spai(seasonal / 25.4, T)

    np.testing.assert_allclose(inches, millimetres, rtol=0, atol=1e-9)


def test_eager_xarray_series_honors_spais_own_calibration_contract(seasonal: np.ndarray) -> None:
    """A short eager series reaches SPAI's two-year floor, not the adapter's 30-year one."""
    short = seasonal[: 10 * 12].copy()
    short[5] = np.nan
    data = xr.DataArray(
        short, dims="time", coords={"time": xr.date_range(f"{START}-01-01", periods=short.size, freq="MS")}
    )

    result = climate_indices.spai(data, 1, T, calibration_year_initial=START, calibration_year_final=START + 9)

    np.testing.assert_array_equal(result.values, indices.spai(short, 1, T, START, START, START + 9, MONTHLY))


def test_zero_spread_cutoff_is_relative_to_each_cells_magnitude() -> None:
    """A varying cell is fitted in any unit; only a cell with no real spread stays missing."""
    varying = np.random.default_rng(7).uniform(0.0, 1e-6, size=(600, 1))
    constant = np.full((600, 1), 3e-7)

    parameters = indices._spai_fit(np.concatenate([varying, constant], axis=1), T)

    assert np.isfinite(parameters["scale"][0])
    assert parameters["scale"][0] > 0.0
    assert np.isnan(parameters["scale"][1])


def test_constant_nonzero_cell_with_a_partial_calibration_window_is_missing() -> None:
    """A non-zero constant cell has no spread even when its calibration window is uneven.

    The first ``scale - 1`` accumulations are missing, so the calendar periods they fall in
    average one fewer calibration year than the others. Those period means then differ by
    rounding, and the pooled anomalies of a constant cell span only that rounding noise,
    which must not be mistaken for a spread to fit (the cutoff is scaled by the raw cell).
    """
    values = np.full(YEARS * 12, 1.1)
    values[:3] = np.nan

    result = _spai(values, scale=3)

    assert np.isnan(result).all()


# ---------------------------------------------------------------------------
# SPAI scores Pearson Type III through the family table's CDF (#1834)
# ---------------------------------------------------------------------------

_PEARSON_SET = {"mean": np.full(12, 5.0), "loc": 1.5, "scale": 40.0, "skew": 1.1}
_PROBABILITY_EPSILON = float(np.finfo(float).eps)


def _scipy_pearson_spai(values: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    """SPAI's Pearson Type III score for supplied ``parameters``, built straight from SciPy."""
    anomalies = values.reshape(-1, 12) - parameters["mean"]
    probabilities = scipy.stats.pearson3.cdf(
        anomalies, parameters["skew"], loc=parameters["loc"], scale=parameters["scale"]
    )
    bounded = np.clip(probabilities, _PROBABILITY_EPSILON, 1.0 - _PROBABILITY_EPSILON)
    return np.clip(scipy.stats.norm.ppf(bounded), -3.09, 3.09).ravel()


def test_pearson_scores_with_scipys_cdf_bit_for_bit_under_the_default_error_policy(seasonal: np.ndarray) -> None:
    """Only the all-ignore policy lets the table's Pearson CDF take the Rust kernel."""
    result = _spai(seasonal, PEARSON, fitting_params=_PEARSON_SET)

    np.testing.assert_array_equal(result, _scipy_pearson_spai(seasonal, _PEARSON_SET))


def test_pearson_runs_the_rust_kernel_under_the_ignore_policy_and_agrees_with_scipy(
    seasonal: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = conftest.NativeRecorder(conftest.import_native())
    monkeypatch.setattr(compute, "_native", recorder)

    with conftest.native_errstate(["pearson_cdf"]):
        probability = _spai(seasonal, PEARSON, fitting_params=_PEARSON_SET, output_scale="probability")

    assert "pearson_cdf" in recorder.calls
    expected = scipy.stats.pearson3.cdf(
        seasonal.reshape(-1, 12) - _PEARSON_SET["mean"], _PEARSON_SET["skew"], loc=1.5, scale=40.0
    )
    np.testing.assert_allclose(
        probability, expected.ravel(), rtol=conftest.NATIVE_PARITY_RTOL, atol=conftest.NATIVE_PARITY_ATOL
    )


@pytest.mark.parametrize("ignore_policy", [False, True], ids=["default", "ignore"])
def test_a_cell_with_nan_parameters_stays_missing_beside_a_fitted_cell(
    seasonal: np.ndarray, ignore_policy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing fit scores NaN on the SciPy path and the Rust path, and leaves its neighbour's score alone."""
    block = np.stack([seasonal, seasonal], axis=1)[:, :, np.newaxis]
    parameters = {
        "mean": np.full(12, 5.0),
        "loc": np.array([[np.nan], [1.5]]),
        "scale": np.array([[np.nan], [40.0]]),
        "skew": np.array([[np.nan], [1.1]]),
    }

    recorder = conftest.NativeRecorder(conftest.import_native()) if ignore_policy else None
    if recorder is not None:
        monkeypatch.setattr(compute, "_native", recorder)
    with conftest.native_errstate(["pearson_cdf"]) if ignore_policy else contextlib.nullcontext():
        result = _spai(block, PEARSON, fitting_params=parameters)

    assert recorder is None or "pearson_cdf" in recorder.calls
    assert np.isnan(result[:, 0]).all()
    np.testing.assert_allclose(
        result[:, 1, 0],
        _scipy_pearson_spai(seasonal, _PEARSON_SET),
        rtol=conftest.NATIVE_PARITY_RTOL,
        atol=conftest.NATIVE_PARITY_ATOL,
    )


def test_a_fitted_grid_scores_alike_on_the_rust_kernel_and_scipy_with_a_degenerate_and_a_fallback_cell(
    seasonal: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fitted parameters are one vector per cell: a constant cell has none (NaN), a failed L-moment fit has zero skew."""
    block = np.stack([seasonal, _seasonal(1), np.full(YEARS * 12, 7.0), _seasonal(2)], axis=1)[:, :, np.newaxis]
    real_fit = lmoments.fit_spatial

    def fail_every_other_column(pooled: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        locs, scales, skews, fitted = real_fit(pooled)
        failed = fitted.copy()
        failed[::2] = False
        return locs, scales, skews, failed

    monkeypatch.setattr(lmoments, "fit_spatial", fail_every_other_column)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        by_scipy = _spai(block, PEARSON, output_scale="probability")
    recorder = conftest.NativeRecorder(conftest.import_native())
    monkeypatch.setattr(compute, "_native", recorder)
    with conftest.native_errstate(["pearson_cdf"]), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        by_rust = _spai(block, PEARSON, output_scale="probability")

    assert "pearson_cdf" in recorder.calls
    for result in (by_scipy, by_rust):
        assert np.isnan(result[:, 2]).all(), "the constant cell has no fit"
        assert np.isfinite(result[:, [0, 1, 3]]).all()
    np.testing.assert_allclose(
        by_rust, by_scipy, rtol=conftest.NATIVE_PARITY_RTOL, atol=conftest.NATIVE_PARITY_ATOL, equal_nan=True
    )
