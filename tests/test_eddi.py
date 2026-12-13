"""Tests for EDDI (Evaporative Demand Drought Index) computation."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from scipy import stats

from climate_indices import compute
from climate_indices.drought import indices
from climate_indices.exceptions import DataShapeError, InvalidArgumentError

# disable logging messages
logging.disable(logging.CRITICAL)

UNEXPECTED_ALL_NANS_MESSAGE = "All-NaN input array does not result in the expected all-NaN result"


def test_hastings_inverse_normal_accuracy():
    """Test that Hastings approximation closely matches scipy.stats.norm.ppf()."""
    from climate_indices.drought.indices import _hastings_inverse_normal

    # test across a range of probability values
    test_probs = np.array([0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999])

    # compute using Hastings approximation
    hastings_result = _hastings_inverse_normal(test_probs)

    # compute using scipy (reference implementation)
    scipy_result = stats.norm.ppf(test_probs)

    # verify close agreement (Hastings approximation is accurate to ~0.00045)
    np.testing.assert_allclose(
        hastings_result,
        scipy_result,
        rtol=1e-3,
        atol=1e-3,
        err_msg="Hastings approximation deviates significantly from scipy.stats.norm.ppf",
    )


@pytest.mark.usefixtures(
    "pet_thornthwaite_mm",
    "data_year_start_monthly",
    "data_year_end_monthly",
    "calibration_year_start_monthly",
    "calibration_year_end_monthly",
)
def test_eddi_all_nans(
    pet_thornthwaite_mm,
    data_year_start_monthly,
    data_year_end_monthly,
    calibration_year_start_monthly,
    calibration_year_end_monthly,
):
    """Test that all-NaN input returns all-NaN output."""
    all_nans = np.full(pet_thornthwaite_mm.shape, np.nan)
    computed_eddi = indices.eddi(
        pet_values=all_nans,
        scale=1,
        data_start_year=data_year_start_monthly,
        calibration_year_initial=calibration_year_start_monthly,
        calibration_year_final=calibration_year_end_monthly,
        periodicity=compute.Periodicity.monthly,
    )
    np.testing.assert_allclose(
        computed_eddi,
        all_nans.flatten(),
        equal_nan=True,
        err_msg=UNEXPECTED_ALL_NANS_MESSAGE,
    )


@pytest.mark.usefixtures(
    "pet_thornthwaite_mm",
    "data_year_start_monthly",
    "data_year_end_monthly",
    "calibration_year_start_monthly",
    "calibration_year_end_monthly",
)
def test_eddi_negative_values(
    pet_thornthwaite_mm,
    data_year_start_monthly,
    data_year_end_monthly,
    calibration_year_start_monthly,
    calibration_year_end_monthly,
):
    """Test that negative PET values are clipped to zero with warning."""
    pet_with_negatives = pet_thornthwaite_mm.copy()
    pet_with_negatives[10:20] = -5.0

    # compute EDDI - should not raise error, just log warning
    computed_eddi = indices.eddi(
        pet_values=pet_with_negatives,
        scale=1,
        data_start_year=data_year_start_monthly,
        calibration_year_initial=calibration_year_start_monthly,
        calibration_year_final=calibration_year_end_monthly,
        periodicity=compute.Periodicity.monthly,
    )

    # verify we got a result (not all NaN)
    assert not np.all(np.isnan(computed_eddi))


@pytest.mark.usefixtures(
    "pet_thornthwaite_mm",
    "data_year_start_monthly",
    "calibration_year_start_monthly",
    "calibration_year_end_monthly",
)
def test_eddi_invalid_array_shape(
    pet_thornthwaite_mm,
    data_year_start_monthly,
    calibration_year_start_monthly,
    calibration_year_end_monthly,
):
    """Test that 3-D+ arrays are rejected with DataShapeError."""
    pet_3d = np.random.rand(10, 12, 5)

    with pytest.raises(DataShapeError, match="Invalid shape of input array"):
        indices.eddi(
            pet_values=pet_3d,
            scale=1,
            data_start_year=data_year_start_monthly,
            calibration_year_initial=calibration_year_start_monthly,
            calibration_year_final=calibration_year_end_monthly,
            periodicity=compute.Periodicity.monthly,
        )


@pytest.mark.usefixtures(
    "pet_thornthwaite_mm",
    "data_year_start_monthly",
    "data_year_end_monthly",
    "calibration_year_start_monthly",
    "calibration_year_end_monthly",
)
def test_eddi_basic_computation(
    pet_thornthwaite_mm,
    data_year_start_monthly,
    data_year_end_monthly,
    calibration_year_start_monthly,
    calibration_year_end_monthly,
):
    """Test EDDI computation with non-parametric empirical ranking."""
    # compute EDDI at 1-month scale
    computed_eddi_1month = indices.eddi(
        pet_values=pet_thornthwaite_mm,
        scale=1,
        data_start_year=data_year_start_monthly,
        calibration_year_initial=calibration_year_start_monthly,
        calibration_year_final=calibration_year_end_monthly,
        periodicity=compute.Periodicity.monthly,
    )

    # verify output shape matches input
    assert computed_eddi_1month.shape == pet_thornthwaite_mm.flatten().shape

    # verify output is within valid range (+/-3.09)
    valid_values = computed_eddi_1month[~np.isnan(computed_eddi_1month)]
    assert np.all(valid_values >= -3.09)
    assert np.all(valid_values <= 3.09)

    # verify we have some non-NaN values
    assert np.sum(~np.isnan(computed_eddi_1month)) > 0

    # compute EDDI at 6-month scale
    computed_eddi_6month = indices.eddi(
        pet_values=pet_thornthwaite_mm.flatten(),
        scale=6,
        data_start_year=data_year_start_monthly,
        calibration_year_initial=calibration_year_start_monthly,
        calibration_year_final=calibration_year_end_monthly,
        periodicity=compute.Periodicity.monthly,
    )

    # verify output shape matches input
    assert computed_eddi_6month.shape == pet_thornthwaite_mm.flatten().shape

    # verify output is within valid range
    valid_values = computed_eddi_6month[~np.isnan(computed_eddi_6month)]
    assert np.all(valid_values >= -3.09)
    assert np.all(valid_values <= 3.09)


@pytest.mark.usefixtures(
    "pet_thornthwaite_mm",
    "data_year_start_monthly",
    "data_year_end_monthly",
    "calibration_year_start_monthly",
    "calibration_year_end_monthly",
)
def test_eddi_hastings_approximation(
    pet_thornthwaite_mm,
    data_year_start_monthly,
    data_year_end_monthly,
    calibration_year_start_monthly,
    calibration_year_end_monthly,
):
    """Test that Hastings approximation produces reasonable z-scores."""
    computed_eddi = indices.eddi(
        pet_values=pet_thornthwaite_mm,
        scale=6,
        data_start_year=data_year_start_monthly,
        calibration_year_initial=calibration_year_start_monthly,
        calibration_year_final=calibration_year_end_monthly,
        periodicity=compute.Periodicity.monthly,
    )

    # verify output shape matches input
    assert computed_eddi.shape == pet_thornthwaite_mm.flatten().shape

    # verify output is within valid range (+/-3.09)
    valid_values = computed_eddi[~np.isnan(computed_eddi)]
    assert np.all(valid_values >= -3.09)
    assert np.all(valid_values <= 3.09)

    # verify we have some non-NaN values
    assert np.sum(~np.isnan(computed_eddi)) > 0

    # verify we get both positive and negative values (drought and wet conditions)
    assert np.any(valid_values > 0)
    assert np.any(valid_values < 0)


@pytest.mark.usefixtures(
    "pet_thornthwaite_mm",
    "data_year_start_monthly",
    "calibration_year_start_monthly",
    "calibration_year_end_monthly",
)
def test_eddi_invalid_periodicity(
    pet_thornthwaite_mm,
    data_year_start_monthly,
    calibration_year_start_monthly,
    calibration_year_end_monthly,
):
    """Test that invalid periodicity raises InvalidArgumentError."""
    pet_values = pet_thornthwaite_mm.flatten()
    with pytest.raises(InvalidArgumentError, match="Invalid periodicity argument"):
        indices.eddi(
            pet_values=pet_values,
            scale=6,
            data_start_year=data_year_start_monthly,
            calibration_year_initial=calibration_year_start_monthly,
            calibration_year_final=calibration_year_end_monthly,
            periodicity="unsupported_value",
        )


@pytest.mark.usefixtures(
    "pet_thornthwaite_mm",
    "data_year_start_monthly",
    "calibration_year_start_monthly",
    "calibration_year_end_monthly",
)
def test_eddi_empirical_ranking(
    pet_thornthwaite_mm,
    data_year_start_monthly,
    calibration_year_start_monthly,
    calibration_year_end_monthly,
):
    """Test that EDDI uses empirical ranking (non-parametric approach)."""
    # create a simple test case with known values
    # 10 years of monthly data (120 values)
    num_years = 10
    num_months = 12
    pet_simple = np.ones(num_years * num_months) * 100.0

    # add variation to a specific month (e.g., January)
    for year in range(num_years):
        # vary January values: 80, 85, 90, 95, 100, 105, 110, 115, 120, 125
        pet_simple[year * num_months] = 80.0 + (year * 5.0)

    # compute EDDI using middle years for calibration
    computed_eddi = indices.eddi(
        pet_values=pet_simple,
        scale=1,
        data_start_year=1900,
        calibration_year_initial=1902,
        calibration_year_final=1907,
        periodicity=compute.Periodicity.monthly,
    )

    # verify we get results
    assert not np.all(np.isnan(computed_eddi))

    # verify the ranking logic: highest PET should give highest (most positive) EDDI
    january_eddi = computed_eddi[::num_months]
    january_eddi_valid = january_eddi[~np.isnan(january_eddi)]

    # verify monotonic relationship (higher PET -> higher EDDI for January)
    if len(january_eddi_valid) > 2:
        assert january_eddi_valid[-1] > january_eddi_valid[0]


@pytest.mark.usefixtures(
    "pet_thornthwaite_mm",
    "data_year_start_monthly",
    "calibration_year_start_monthly",
    "calibration_year_end_monthly",
)
def test_eddi_2d_array(
    pet_thornthwaite_mm,
    data_year_start_monthly,
    calibration_year_start_monthly,
    calibration_year_end_monthly,
):
    """Test that 2-D arrays are properly flattened and processed."""
    num_months = pet_thornthwaite_mm.size
    num_years = num_months // 12
    pet_2d = pet_thornthwaite_mm.reshape(num_years, 12)

    computed_eddi = indices.eddi(
        pet_values=pet_2d,
        scale=1,
        data_start_year=data_year_start_monthly,
        calibration_year_initial=calibration_year_start_monthly,
        calibration_year_final=calibration_year_end_monthly,
        periodicity=compute.Periodicity.monthly,
    )

    # verify output is 1-D
    assert len(computed_eddi.shape) == 1

    # verify output has same total size as input
    assert computed_eddi.size == pet_2d.size


def test_eddi_noaa_tukey_ranking():
    """EDDI should use NOAA's zero-based Tukey plotting position."""
    from climate_indices.drought.indices import _hastings_inverse_normal

    pet = np.arange(36, dtype=float)
    result = indices.eddi(
        pet_values=pet,
        scale=1,
        data_start_year=2000,
        calibration_year_initial=2000,
        calibration_year_final=2002,
        periodicity=compute.Periodicity.monthly,
    )

    expected = _hastings_inverse_normal(np.array([0.66 / 3.33]))[0]
    assert result[0] == pytest.approx(expected)


def test_eddi_noaa_rank_includes_leading_scale_pad():
    """Leading scale pads occupy their NOAA rank positions."""
    from climate_indices.drought.indices import _hastings_inverse_normal

    pet = np.arange(1, 37, dtype=float)
    result = indices.eddi(
        pet_values=pet,
        scale=3,
        data_start_year=2000,
        calibration_year_initial=2000,
        calibration_year_final=2002,
        periodicity=compute.Periodicity.monthly,
    )

    expected = _hastings_inverse_normal(np.array([1.66 / 3.33]))[0]
    assert result[12] == pytest.approx(expected)


def test_eddi_calibration_start_before_data():
    """Test that calibration start year before data start year raises InvalidArgumentError."""
    num_years = 10
    pet_simple = np.ones(num_years * 12) * 100.0
    data_start_year = 2000

    with pytest.raises(InvalidArgumentError, match="calibration start year"):
        indices.eddi(
            pet_values=pet_simple,
            scale=1,
            data_start_year=data_start_year,
            calibration_year_initial=1999,
            calibration_year_final=2005,
            periodicity=compute.Periodicity.monthly,
        )


def test_eddi_calibration_end_after_data():
    """Test that calibration end year after data end year raises InvalidArgumentError."""
    num_years = 10
    pet_simple = np.ones(num_years * 12) * 100.0
    data_start_year = 2000

    with pytest.raises(InvalidArgumentError, match="calibration end year"):
        indices.eddi(
            pet_values=pet_simple,
            scale=1,
            data_start_year=data_start_year,
            calibration_year_initial=2002,
            calibration_year_final=2015,
            periodicity=compute.Periodicity.monthly,
        )


def test_eddi_calibration_start_after_end():
    """Test that calibration start year after end year raises InvalidArgumentError."""
    num_years = 10
    pet_simple = np.ones(num_years * 12) * 100.0
    data_start_year = 2000

    with pytest.raises(InvalidArgumentError, match="initial year"):
        indices.eddi(
            pet_values=pet_simple,
            scale=1,
            data_start_year=data_start_year,
            calibration_year_initial=2005,
            calibration_year_final=2002,
            periodicity=compute.Periodicity.monthly,
        )


@pytest.mark.usefixtures(
    "data_year_start_daily",
    "calibration_year_start_daily",
    "calibration_year_end_daily",
)
def test_eddi_daily_periodicity(
    data_year_start_daily,
    calibration_year_start_daily,
    calibration_year_end_daily,
):
    """Test EDDI computation with daily periodicity."""
    num_years = calibration_year_end_daily - data_year_start_daily + 1
    total_days = num_years * 366

    # generate seasonal sinusoidal pattern (higher in summer, lower in winter)
    rng = np.random.default_rng(seed=42)
    day_of_year = np.tile(np.arange(366), num_years)
    seasonal_pattern = 100.0 + 50.0 * np.sin(2 * np.pi * day_of_year / 366)
    pet_daily = seasonal_pattern + rng.uniform(-10.0, 10.0, total_days)

    computed_eddi = indices.eddi(
        pet_values=pet_daily,
        scale=1,
        data_start_year=data_year_start_daily,
        calibration_year_initial=calibration_year_start_daily,
        calibration_year_final=calibration_year_end_daily,
        periodicity=compute.Periodicity.daily,
    )

    # verify output shape matches input
    assert computed_eddi.shape == (total_days,)

    # verify output is within valid range (+/-3.09)
    valid_values = computed_eddi[~np.isnan(computed_eddi)]
    assert np.all(valid_values >= -3.09)
    assert np.all(valid_values <= 3.09)

    # verify we have some non-NaN values
    assert np.sum(~np.isnan(computed_eddi)) > 0


def test_eddi_insufficient_climatology():
    """Test that periods with insufficient climatology (<2 valid values) result in NaN."""
    num_years = 5
    rng = np.random.default_rng(seed=42)
    pet_simple = rng.uniform(50.0, 150.0, num_years * 12)

    # set ALL February values to NaN to force len(climatology_valid) < 2
    for year in range(num_years):
        pet_simple[year * 12 + 1] = np.nan

    computed_eddi = indices.eddi(
        pet_values=pet_simple,
        scale=1,
        data_start_year=2000,
        calibration_year_initial=2000,
        calibration_year_final=2004,
        periodicity=compute.Periodicity.monthly,
    )

    eddi_2d = computed_eddi.reshape(num_years, 12)

    # verify February (index 1) values are all NaN
    assert np.all(np.isnan(eddi_2d[:, 1]))

    # verify other months have at least some non-NaN values
    for month_idx in range(12):
        if month_idx != 1:
            assert np.any(~np.isnan(eddi_2d[:, month_idx]))


def test_eddi_mixed_nan_positions():
    """Test that scattered NaN positions in input produce NaN in output at same positions."""
    num_years = 10
    rng = np.random.default_rng(seed=42)
    pet_simple = rng.uniform(50.0, 200.0, num_years * 12)

    nan_positions = [5, 15, 30, 72, 99]
    for pos in nan_positions:
        pet_simple[pos] = np.nan

    computed_eddi = indices.eddi(
        pet_values=pet_simple,
        scale=1,
        data_start_year=2000,
        calibration_year_initial=2002,
        calibration_year_final=2007,
        periodicity=compute.Periodicity.monthly,
    )

    # verify NaN positions in input produce NaN in output
    for pos in nan_positions:
        assert np.isnan(computed_eddi[pos])

    # verify non-NaN positions produce valid z-scores
    valid_mask = ~np.isnan(computed_eddi)
    valid_values = computed_eddi[valid_mask]
    if len(valid_values) > 0:
        assert np.all(valid_values >= -3.09)
        assert np.all(valid_values <= 3.09)
