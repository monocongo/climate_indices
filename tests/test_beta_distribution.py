"""The beta distribution on ``standardized_index()`` (issue #1169, ADR-0024)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.stats

from climate_indices import compute
from climate_indices.drought import indices
from climate_indices.exceptions import InvalidArgumentError, ShortCalibrationWarning

_MONTHLY = compute.Periodicity.monthly
_DAILY = compute.Periodicity.daily

# the two calendar months of the helpers that carry a partial boundary mass
_ZERO_MONTH = 0
_ONE_MONTH = 1
_ZERO_FRACTION = 0.5
_ONE_FRACTION = 0.25


def _bounded_monthly(years: int = 60, seed: int = 1169) -> np.ndarray:
    """A (years, 12) bounded series: an interior beta sample, half zeros, and a quarter ones."""
    values = np.random.default_rng(seed).beta(2.0, 5.0, size=(years, 12))
    values[: years // 2, _ZERO_MONTH] = 0.0
    values[: years // 4, _ONE_MONTH] = 1.0
    return values


def _score(probability: float) -> float:
    """The standard-normal score of a cumulative probability."""
    return float(scipy.stats.norm.ppf(probability))


def test_beta_standardizes_a_bounded_series_to_a_standard_normal() -> None:
    """A long sample from a beta distribution standardizes to a standard normal per step."""
    values = _bounded_monthly(years=200)
    years, months = values.shape

    standardized = indices.standardized_index(
        values.ravel(),
        scale=1,
        distribution=indices.Distribution.beta,
        data_start_year=1900,
        calibration_year_initial=1900,
        calibration_year_final=1900 + years - 1,
        periodicity=_MONTHLY,
        aggregation="mean",
    ).reshape(years, months)

    for month in (2, 5, 11):
        column = standardized[:, month]
        assert np.nanmean(column) == pytest.approx(0.0, abs=0.15)
        assert np.nanstd(column) == pytest.approx(1.0, abs=0.15)
        assert scipy.stats.kstest(column, "norm").pvalue > 0.01


@pytest.mark.filterwarnings("error::climate_indices.exceptions.CalibrationPeriodClampedWarning")
def test_beta_recovers_the_shape_parameters_of_a_synthetic_sample() -> None:
    """The method of moments recovers known shape parameters from a large sample."""
    alphas, betas = 2.0, 5.0
    values = np.random.default_rng(23).beta(alphas, betas, size=(20000, 12))

    fitted_alphas, fitted_betas, probabilities_of_zero, probabilities_of_one = compute.beta_parameters(
        values, 1900, 1900, 1900 + 20000 - 1, _MONTHLY
    )

    # a sample of 20000 per step leaves the method of moments within about 3 percent
    np.testing.assert_allclose(fitted_alphas, np.full(12, alphas), rtol=0.05, atol=0.0)
    np.testing.assert_allclose(fitted_betas, np.full(12, betas), rtol=0.05, atol=0.0)
    assert np.all(probabilities_of_zero == 0.0)
    assert np.all(probabilities_of_one == 0.0)


def test_supplied_parameters_reproduce_the_probability_integral_transform() -> None:
    """The transform is p0 + (1 - p0 - p1) * F(x), mapped to the standard normal."""
    values = _bounded_monthly(years=40)
    alphas, betas, probabilities_of_zero, probabilities_of_one = compute.beta_parameters(
        values, 1900, 1900, 1939, _MONTHLY
    )
    np.testing.assert_allclose(probabilities_of_zero[_ZERO_MONTH], _ZERO_FRACTION, rtol=0, atol=0.0)
    assert probabilities_of_one[_ONE_MONTH] == _ONE_FRACTION

    standardized = compute.transform_fitted_beta(
        values,
        1900,
        1900,
        1939,
        _MONTHLY,
        alphas,
        betas,
        probabilities_of_zero,
        probabilities_of_one,
    )

    # the beta CDF is exactly 0 at 0 and exactly 1 at 1, so one formula covers every value
    expected = scipy.stats.norm.ppf(
        probabilities_of_zero
        + (1.0 - probabilities_of_zero - probabilities_of_one)
        * scipy.stats.beta.cdf(np.clip(values, 0.0, 1.0), alphas, betas)
    )
    np.testing.assert_allclose(standardized, expected, rtol=0, atol=1e-12)

    # the boundary rows carry their own mass, not the interior CDF at that value
    np.testing.assert_allclose(standardized[:20, _ZERO_MONTH], _score(_ZERO_FRACTION), rtol=0, atol=1e-12)
    np.testing.assert_allclose(standardized[:10, _ONE_MONTH], _score(1.0 - _ONE_FRACTION), rtol=0, atol=1e-12)


def test_boundary_values_score_their_own_mass_at_both_ends() -> None:
    """A zero scores at the top of the lower mass and a one at the bottom of the upper."""
    ones = np.ones(12)
    values = np.empty((3, 12))
    values[0, :] = 0.0
    values[1, :] = 1.0
    values[2, :] = 0.5
    # equal masses at the two boundaries, so the mirror of a placement is its negative
    equal = ones * 0.25

    for handling in ("classic", "center_of_mass", "mean_zero"):
        standardized = compute.transform_fitted_beta(
            values, 1900, 1900, 1902, _MONTHLY, ones * 2.0, ones * 5.0, equal, equal, zero_handling=handling
        )
        np.testing.assert_allclose(standardized[0, :], -standardized[1, :], rtol=0, atol=1e-12)
        assert np.all(standardized[2, :] < standardized[1, :])
        assert np.all(standardized[2, :] > standardized[0, :])

    distributed = compute.transform_fitted_beta(
        values, 1900, 1900, 1902, _MONTHLY, ones * 2.0, ones * 5.0, ones * 0.3, ones * 0.2
    )
    np.testing.assert_allclose(distributed[0, :], _score(0.3), rtol=0, atol=1e-12)
    np.testing.assert_allclose(distributed[1, :], _score(0.8), rtol=0, atol=1e-12)

    probability_scale = compute.transform_fitted_beta(
        values,
        1900,
        1900,
        1902,
        _MONTHLY,
        ones * 2.0,
        ones * 5.0,
        ones * 0.5,
        ones * 0.5,
        output_scale="probability",
    )
    np.testing.assert_allclose(probability_scale[0, :], 0.5, rtol=0, atol=1e-12)
    np.testing.assert_allclose(probability_scale[1, :], 0.5, rtol=0, atol=1e-12)

    # distinct masses separate the two boundaries on the non-normal scales too
    scales: tuple[tuple[compute.OutputScale, float, float], ...] = (("probability", 0.15, 0.9), ("bounded", -0.7, 0.8))
    for output_scale, lower, upper in scales:
        scaled = compute.transform_fitted_beta(
            values,
            1900,
            1900,
            1902,
            _MONTHLY,
            ones * 2.0,
            ones * 5.0,
            ones * 0.3,
            ones * 0.2,
            output_scale=output_scale,
            zero_handling="center_of_mass",
        )
        np.testing.assert_allclose(scaled[0, :], lower, rtol=0, atol=1e-12)
        np.testing.assert_allclose(scaled[1, :], upper, rtol=0, atol=1e-12)

    center = compute.transform_fitted_beta(
        values, 1900, 1900, 1902, _MONTHLY, ones * 2.0, ones * 5.0, equal, equal, zero_handling="center_of_mass"
    )
    np.testing.assert_allclose(center[0, :], _score(0.125), rtol=0, atol=1e-12)
    np.testing.assert_allclose(center[1, :], _score(0.875), rtol=0, atol=1e-12)

    mean_zero = compute.transform_fitted_beta(
        values, 1900, 1900, 1902, _MONTHLY, ones * 2.0, ones * 5.0, equal, equal, zero_handling="mean_zero"
    )
    tail_mean = float(scipy.stats.norm.pdf(scipy.stats.norm.ppf(0.25)) / 0.25)
    np.testing.assert_allclose(mean_zero[0, :], -tail_mean, rtol=0, atol=1e-12)
    np.testing.assert_allclose(mean_zero[1, :], tail_mean, rtol=0, atol=1e-12)


def test_all_zero_and_all_one_steps_score_their_own_extreme_end() -> None:
    """A step that never leaves one boundary scores that end, as gamma reads an all-zero step."""
    values = np.random.default_rng(9).beta(2.0, 5.0, size=(30, 12))
    values[:, _ZERO_MONTH] = 0.0
    values[:, _ONE_MONTH] = 1.0

    standardized = compute.transform_fitted_beta(values, 1900, 1900, 1929, _MONTHLY)

    assert np.all(np.isneginf(standardized[:, _ZERO_MONTH]))
    assert np.all(np.isposinf(standardized[:, _ONE_MONTH]))
    # the fitted shape parameters are missing for those steps, because the interior holds
    # no calibration value, while the boundary values still score from their own mass
    alphas, betas, _, _ = compute.beta_parameters(values, 1900, 1900, 1929, _MONTHLY)
    assert not np.isfinite(alphas[_ZERO_MONTH])
    assert not np.isfinite(betas[_ZERO_MONTH])

    clipped = indices.standardized_index(
        values.ravel(),
        scale=1,
        distribution=indices.Distribution.beta,
        data_start_year=1900,
        calibration_year_initial=1900,
        calibration_year_final=1929,
        periodicity=_MONTHLY,
        aggregation="mean",
    ).reshape(values.shape)
    assert np.all(clipped[:, _ZERO_MONTH] == indices._FITTED_INDEX_VALID_MIN)
    assert np.all(clipped[:, _ONE_MONTH] == indices._FITTED_INDEX_VALID_MAX)


def test_out_of_support_values_are_rejected_rather_than_clipped() -> None:
    """A value outside [0, 1] is a data error, and the support tolerance is narrow."""
    for value in (1.5, -0.2, 1.0 + 1e-9):
        with pytest.raises(InvalidArgumentError, match="only values in"):
            compute.transform_fitted_beta(np.full((2, 12), value), 1900, 1900, 1901, _MONTHLY)

    # the message carries the offending span at full precision
    with pytest.raises(InvalidArgumentError, match=r"span \[1\.5, 1\.5\]"):
        compute.transform_fitted_beta(np.full((2, 12), 1.5), 1900, 1900, 1901, _MONTHLY)

    # a windowed mean over bounded values can round a few ulps outside, which is a one
    standardized = compute.transform_fitted_beta(
        np.full((2, 12), 1.0 + 1e-13),
        1900,
        1900,
        1901,
        _MONTHLY,
        np.full(12, 2.0),
        np.full(12, 5.0),
        np.zeros(12),
        np.ones(12),
    )
    assert np.all(np.isposinf(standardized))


def test_mass_sum_above_one_is_rejected() -> None:
    """Masses that leave the interior a negative probability are rejected."""
    ones = np.ones(12)
    with pytest.raises(ValueError, match="must not sum above 1"):
        compute.transform_fitted_beta(
            np.full((2, 12), 0.5), 1900, 1900, 1901, _MONTHLY, ones * 2.0, ones * 5.0, ones * 0.7, ones * 0.7
        )


def test_a_spatial_mass_pair_is_summed_on_the_block_axes() -> None:
    """A period-only mass is checked on the period axis, so the pair the transform mixes is the pair rejected."""
    ones = np.ones(12)
    values = np.full((2, 12, 12), 0.5)
    probabilities_of_zero = ones * 0.1
    probabilities_of_zero[0] = 0.8
    probabilities_of_one = np.zeros((12, 12))
    probabilities_of_one[0, 1] = 0.6

    # month 0 and cell 1 carry 0.8 + 0.6, which leaves the interior a negative probability
    with pytest.raises(ValueError, match="must not sum above 1"):
        compute.transform_fitted_beta(
            values,
            1900,
            1900,
            1901,
            _MONTHLY,
            ones * 2.0,
            ones * 5.0,
            probabilities_of_zero,
            probabilities_of_one,
        )

    # the same call without the overlapping cell is accepted and scores monotonically
    accepted = compute.transform_fitted_beta(
        np.broadcast_to(np.array([0.25, 0.75])[:, None, None], (2, 12, 12)),
        1900,
        1900,
        1901,
        _MONTHLY,
        ones * 2.0,
        ones * 5.0,
        probabilities_of_zero,
        probabilities_of_one * 0.0,
    )
    assert np.all(np.diff(accepted[:, 0, 1]) > 0.0)


def test_a_step_without_calibration_data_is_missing() -> None:
    """A calendar step with no calibration value has no defined mass, so it is NaN."""
    values = _bounded_monthly(years=40)
    values[10:, 3] = np.nan

    standardized = compute.transform_fitted_beta(values, 1900, 1900, 1939, _MONTHLY)

    assert np.all(np.isnan(standardized[10:, 3]))
    assert np.all(np.isfinite(standardized[:10, 3]))


def test_fitting_parameters_round_trip_through_the_pipeline() -> None:
    """A fitted parameter set reproduces the same values when passed back in."""
    values = _bounded_monthly(years=40)
    arguments = {
        "scale": 1,
        "distribution": indices.Distribution.beta,
        "data_start_year": 1900,
        "calibration_year_initial": 1900,
        "calibration_year_final": 1939,
        "periodicity": _MONTHLY,
        "aggregation": "mean",
    }
    fitted = indices.standardized_index(values.ravel(), **arguments)

    alphas, betas, probabilities_of_zero, probabilities_of_one = compute.beta_parameters(
        values, 1900, 1900, 1939, _MONTHLY
    )
    reused = indices.standardized_index(
        values.ravel(),
        fitting_params={
            "alpha": alphas,
            "beta": betas,
            "prob_zero": probabilities_of_zero,
            "prob_one": probabilities_of_one,
        },
        **arguments,
    )

    np.testing.assert_allclose(reused, fitted, rtol=0, atol=1e-12)


def test_beta_serves_daily_data_and_mean_aggregation() -> None:
    """The daily layout and a scale above one both run, and the fit covers every day."""
    values = np.random.default_rng(5).beta(2.0, 5.0, size=(10, 366))

    standardized = indices.standardized_index(
        values.ravel(),
        scale=7,
        distribution=indices.Distribution.beta,
        data_start_year=1900,
        calibration_year_initial=1900,
        calibration_year_final=1909,
        periodicity=_DAILY,
        aggregation="mean",
    ).reshape(values.shape)

    assert standardized.shape == values.shape
    assert np.count_nonzero(np.isnan(standardized)) == 6  # the leading scale - 1 pad
    assert np.nanmean(standardized) == pytest.approx(0.0, abs=0.15)


def test_beta_is_rejected_where_the_surface_does_not_support_it() -> None:
    """Beta is the bounded family of standardized_index() alone."""
    values = _bounded_monthly(years=40)
    arguments = {
        "scale": 1,
        "data_start_year": 1900,
        "calibration_year_initial": 1900,
        "calibration_year_final": 1939,
        "periodicity": _MONTHLY,
    }

    with pytest.raises(InvalidArgumentError, match="standardized_index") as rejected:
        indices.spi(values.ravel() * 100.0, distribution=indices.Distribution.beta, **arguments)
    assert "Unsupported distribution" in str(rejected.value)
    with pytest.raises(InvalidArgumentError, match="Unsupported distribution"):
        indices.spei(
            values.ravel() * 100.0,
            values.ravel() * 10.0,
            distribution=indices.Distribution.beta,
            **arguments,
        )
    with pytest.raises(InvalidArgumentError, match="Unsupported distribution"):
        indices.fit_diagnostics(values.ravel(), distribution=indices.Distribution.beta, **arguments)


def test_only_the_exact_boundary_values_belong_to_a_mass() -> None:
    """A value a few ulps inside a boundary is an interior observation, not a mass."""
    ones = np.ones(12)
    values = np.empty((2, 12))
    values[0, :] = 1e-13
    values[1, :] = 1.0 - 1e-13
    exact = np.empty((2, 12))
    exact[0, :] = 0.0
    exact[1, :] = 1.0
    # no calibrated mass at either boundary, so an exact boundary value scores its end;
    # U-shaped shapes keep both tails away from the float64 saturation that a steep
    # interior CDF reaches, so a near-boundary value still has a finite score
    masses = np.zeros(12)
    arguments = (1900, 1900, 1902, _MONTHLY, ones * 0.5, ones * 0.5, masses, masses)

    near = compute.transform_fitted_beta(values, *arguments)
    at_boundary = compute.transform_fitted_beta(exact, *arguments)

    # the interior CDF decides a near-boundary value: finite, large, and not the extreme
    assert np.all(np.isfinite(near))
    assert np.all(near[0, :] < -3.0)
    assert np.all(near[1, :] > 3.0)
    assert np.all(np.isneginf(at_boundary[0, :]))
    assert np.all(np.isposinf(at_boundary[1, :]))


def test_a_value_the_support_band_accepts_is_treated_as_its_boundary() -> None:
    """A tolerated out-of-range value is a rounded boundary value, so its mass applies."""
    values = np.array([[0.0, 1.0, -1e-13, 1.0 + 1e-13] * 3])
    ones = np.ones(12)
    masses = (ones * 0.2, ones * 0.3)

    standardized = compute.transform_fitted_beta(
        values, 1900, 1900, 1900, _MONTHLY, ones * 0.5, ones * 0.5, *masses, zero_handling="center_of_mass"
    )
    # each band value shares the placement its exact boundary receives
    np.testing.assert_allclose(standardized[0, 2], standardized[0, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(standardized[0, 3], standardized[0, 1], rtol=0, atol=1e-12)

    # an undefined mass makes every boundary value missing, the band values included
    undefined = compute.transform_fitted_beta(
        values, 1900, 1900, 1900, _MONTHLY, ones * 0.5, ones * 0.5, np.full(12, np.nan), np.full(12, np.nan)
    )
    assert np.all(np.isnan(undefined))


def test_supplying_the_shapes_alone_counts_only_the_masses() -> None:
    """The masses are counted without a fit, so no calibration warning is emitted."""
    values = _bounded_monthly(years=20)
    ones = np.ones(12)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        standardized = compute.transform_fitted_beta(values, 1900, 1900, 1919, _MONTHLY, ones * 2.0, ones * 5.0)

    assert np.all(np.isfinite(standardized[5:, 2]))
    # a fit over the 20-year record would warn that the calibration period is short
    assert not [warning for warning in caught if issubclass(warning.category, ShortCalibrationWarning)]


def test_the_pipeline_rejects_a_negative_beta_value_rather_than_clipping_it() -> None:
    """The beta branch of standardized_index() sees the raw values, so a negative raises."""
    values = _bounded_monthly(years=40)
    values[0, 2] = -0.001

    with pytest.raises(InvalidArgumentError, match="only values in"):
        indices.standardized_index(
            values.ravel(),
            scale=1,
            distribution=indices.Distribution.beta,
            data_start_year=1900,
            calibration_year_initial=1900,
            calibration_year_final=1939,
            periodicity=_MONTHLY,
            aggregation="mean",
        )


def test_a_masked_value_is_missing_for_the_beta_fit_and_transform() -> None:
    """A mask is a missing marker, as the other distributions treat it."""
    data = np.full((20, 12), 0.5)
    mask = np.zeros_like(data, dtype=bool)
    mask[:10, 0] = True
    masked = np.ma.masked_array(data, mask=mask)
    masked.data[:10, 0] = 0.999999

    alphas, betas, probabilities_of_zero, probabilities_of_one = compute.beta_parameters(
        masked, 1900, 1900, 1919, _MONTHLY
    )

    # the ten unmasked 0.5 values have no sample variance, so the step has no shape
    assert np.isnan(alphas[0])
    assert np.isnan(betas[0])
    standardized = compute.transform_fitted_beta(masked, 1900, 1900, 1919, _MONTHLY)
    assert np.all(np.isnan(standardized[:10, 0]))


def test_a_single_supplied_mass_that_overflows_the_pair_is_rejected() -> None:
    """The resolver rejects a supplied mass that the fitted other mass pushes above 1."""
    values = _bounded_monthly(years=40)
    ones = np.ones(12)

    for probabilities_of_zero, probabilities_of_one in ((ones * 0.9, None), (None, ones * 0.9)):
        with pytest.raises(ValueError, match="must not sum above 1"):
            compute.transform_fitted_beta(
                values,
                1900,
                1900,
                1939,
                _MONTHLY,
                ones * 2.0,
                ones * 5.0,
                probabilities_of_zero,
                probabilities_of_one,
            )


def test_a_stray_prob_one_on_a_gamma_fit_stays_ignored() -> None:
    """Gamma still ignores the mass at 1, so an existing caller's key changes nothing."""
    values = np.random.default_rng(11).gamma(2.0, 30.0, size=(40, 12)) + 1.0
    arguments = {
        "scale": 1,
        "distribution": indices.Distribution.gamma,
        "data_start_year": 1900,
        "calibration_year_initial": 1900,
        "calibration_year_final": 1939,
        "periodicity": _MONTHLY,
    }
    probabilities_of_zero = np.full(12, 0.8)

    with_stray = indices.spi(
        values.ravel(), fitting_params={"prob_zero": probabilities_of_zero, "prob_one": np.full(12, 0.5)}, **arguments
    )
    without = indices.spi(values.ravel(), fitting_params={"prob_zero": probabilities_of_zero}, **arguments)

    np.testing.assert_array_equal(with_stray, without)


def test_the_shape_parameters_come_from_the_interior_sample_variance() -> None:
    """The moment fit uses the strict interior and the sample variance, ddof=1."""
    values = np.full((4, 12), 0.5)
    values[:, 0] = [0.25, 0.75, 0.0, 1.0]

    alphas, betas, probabilities_of_zero, probabilities_of_one = compute.beta_parameters(
        values, 1900, 1900, 1903, _MONTHLY
    )

    # the interior 0.25 and 0.75 have mean 0.5 and sample variance 0.125, so c is 1
    assert alphas[0] == pytest.approx(0.5)
    assert betas[0] == pytest.approx(0.5)
    assert probabilities_of_zero[0] == 0.25
    assert probabilities_of_one[0] == 0.25


def test_the_masses_and_shapes_come_from_the_calibration_window_only() -> None:
    """A boundary value outside the calibration period does not enter either mass."""
    values = np.full((60, 12), 0.5)
    values[40:, 4] = 0.0
    values[40:, 5] = 1.0

    _, _, probabilities_of_zero, probabilities_of_one = compute.beta_parameters(values, 1900, 1900, 1939, _MONTHLY)

    assert probabilities_of_zero[4] == 0.0
    assert probabilities_of_one[5] == 0.0


def test_the_supplied_shapes_count_the_masses_over_the_calibration_window() -> None:
    """The resolver counts a missing mass over the calibration rows, not over the whole record."""
    values = np.full((60, 12), 0.5)
    values[40:, 4] = 0.0
    values[40:, 5] = 1.0
    shapes = (np.full(12, 2.0), np.full(12, 5.0))

    partial = compute.transform_fitted_beta(values, 1900, 1900, 1939, _MONTHLY, *shapes)
    whole = compute.transform_fitted_beta(values, 1900, 1900, 1959, _MONTHLY, *shapes)

    # outside the calibration window these boundaries belong to no mass, so they score as their own
    # extreme end; counting them over the whole record would place them at a finite mass instead
    assert np.all(np.isneginf(partial[40:, 4]))
    assert np.all(np.isposinf(partial[40:, 5]))
    assert np.all(np.isfinite(whole[40:, 4]))
    np.testing.assert_allclose(partial[:40, 6], whole[:40, 6], rtol=0, atol=1e-12)


def test_a_calendar_step_with_no_calibration_value_has_no_mass() -> None:
    """A step the calibration period never covers reports NaN masses and NaN values."""
    values = _bounded_monthly(years=60)
    values[:40, 6] = np.nan

    alphas, _, probabilities_of_zero, probabilities_of_one = compute.beta_parameters(values, 1900, 1900, 1939, _MONTHLY)
    assert np.isnan(probabilities_of_zero[6])
    assert np.isnan(probabilities_of_one[6])
    assert np.isnan(alphas[6])

    standardized = compute.transform_fitted_beta(values, 1900, 1900, 1939, _MONTHLY)
    assert np.all(np.isnan(standardized[40:, 6]))


def test_invalid_supplied_masses_are_rejected() -> None:
    """A supplied boundary mass is validated for shape and range, prob_one included."""
    values = _bounded_monthly(years=40)
    arguments = {
        "scale": 1,
        "distribution": indices.Distribution.beta,
        "data_start_year": 1900,
        "calibration_year_initial": 1900,
        "calibration_year_final": 1939,
        "periodicity": _MONTHLY,
        "aggregation": "mean",
    }
    for fitting_params in (
        {"prob_one": np.full(11, 0.25)},
        {"prob_one": np.full(12, 1.5)},
        {"prob_one": np.full(12, -0.2)},
        {"prob_zero": np.full(12, -0.1)},
    ):
        with pytest.raises(ValueError, match="prob_(one|zero)"):
            indices.standardized_index(values.ravel(), fitting_params=fitting_params, **arguments)


def test_partially_supplied_fitting_parameters_reproduce_the_fit() -> None:
    """A parameter left out is fitted, and the rest are used as given."""
    values = _bounded_monthly(years=40)
    arguments = {
        "scale": 1,
        "distribution": indices.Distribution.beta,
        "data_start_year": 1900,
        "calibration_year_initial": 1900,
        "calibration_year_final": 1939,
        "periodicity": _MONTHLY,
        "aggregation": "mean",
    }
    fitted = indices.standardized_index(values.ravel(), **arguments)
    alphas, betas, probabilities_of_zero, probabilities_of_one = compute.beta_parameters(
        values, 1900, 1900, 1939, _MONTHLY
    )

    for fitting_params in (
        {"alpha": alphas, "beta": betas},
        {"prob_zero": probabilities_of_zero, "prob_one": probabilities_of_one},
    ):
        reused = indices.standardized_index(values.ravel(), fitting_params=fitting_params, **arguments)
        np.testing.assert_allclose(reused, fitted, rtol=0, atol=1e-12)

    # a supplied mass that differs from the fit must change the result, so a discarded
    # parameter cannot pass unnoticed
    shifted = indices.standardized_index(
        values.ravel(),
        fitting_params={
            "alpha": alphas,
            "beta": betas,
            "prob_zero": probabilities_of_zero,
            "prob_one": probabilities_of_one + 0.05,
        },
        **arguments,
    )
    assert not np.allclose(shifted, fitted)


@pytest.mark.parametrize("supplied_shapes", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("supplied_masses", [(False, False), (True, False), (False, True), (True, True)])
def test_resolver_preserves_every_supplied_parameter_combination(
    supplied_shapes: tuple[bool, bool], supplied_masses: tuple[bool, bool]
) -> None:
    """Resolve omitted parameters without replacing supplied values or modifying the caller's dictionary."""
    values = _bounded_monthly(years=40)
    fitted: dict[str, np.ndarray] = dict(
        zip(
            ("alpha", "beta", "prob_zero", "prob_one"),
            compute.beta_parameters(values, 1900, 1900, 1939, _MONTHLY),
            strict=True,
        )
    )
    overrides = {name: np.full(12, value) for name, value in zip(fitted, (7.0, 9.0, 0.1, 0.2), strict=True)}
    params = {
        name: overrides[name] if supplied else None
        for name, supplied in zip(fitted, (*supplied_shapes, *supplied_masses), strict=True)
    }
    original = params.copy()

    resolved = compute.FittedDistribution.resolve(values, indices.Distribution.beta, 1900, 1900, 1939, _MONTHLY, params)

    for name, parameter in original.items():
        expected = fitted[name] if parameter is None else parameter
        np.testing.assert_array_equal(resolved.parameters[name], expected)
        assert params[name] is parameter


@pytest.mark.parametrize("shape", ["alpha", "beta"])
def test_a_single_supplied_shape_is_not_overwritten(shape: str) -> None:
    """Fit only the omitted shape, even when the supplied shape differs from the fit."""
    values = _bounded_monthly(years=40)
    alphas, betas, probabilities_of_zero, probabilities_of_one = compute.beta_parameters(
        values, 1900, 1900, 1939, _MONTHLY
    )
    supplied = np.full(12, 7.0)
    expected = compute.transform_fitted_beta(
        values,
        1900,
        1900,
        1939,
        _MONTHLY,
        supplied if shape == "alpha" else alphas,
        supplied if shape == "beta" else betas,
        probabilities_of_zero,
        probabilities_of_one,
    )
    actual = indices.standardized_index(
        values.ravel(),
        scale=1,
        distribution=indices.Distribution.beta,
        data_start_year=1900,
        calibration_year_initial=1900,
        calibration_year_final=1939,
        periodicity=_MONTHLY,
        fitting_params={shape: supplied},
        aggregation="mean",
    )
    expected = np.clip(expected.ravel(), indices._FITTED_INDEX_VALID_MIN, indices._FITTED_INDEX_VALID_MAX)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("shape", ["alpha", "beta"])
@pytest.mark.parametrize("invalid", [0.0, -1.0, np.inf, -np.inf])
def test_invalid_supplied_shapes_raise(shape: str, invalid: float) -> None:
    """A supplied shape must be positive and finite, or NaN for a missing fit."""
    params = {"alpha": np.full(12, 2.0), "beta": np.full(12, 5.0)}
    params[shape][0] = invalid
    with pytest.raises(ValueError, match=rf"{shape}.*finite and positive"):
        compute.transform_fitted_beta(
            np.full((40, 12), 0.5), 1900, 1900, 1939, _MONTHLY, params["alpha"], params["beta"]
        )
    with pytest.raises(ValueError, match=rf"{shape}.*finite and positive"):
        indices.standardized_index(
            np.full(480, 0.5),
            scale=1,
            distribution=indices.Distribution.beta,
            data_start_year=1900,
            calibration_year_initial=1900,
            calibration_year_final=1939,
            periodicity=_MONTHLY,
            fitting_params=params,
        )


def test_nan_supplied_shapes_preserve_missing_interior_and_boundary_scores() -> None:
    """A NaN shape marks an unavailable fit, but the boundary masses still score."""
    values = np.full((3, 12), 0.5)
    values[0, :] = 0.0
    values[1, :] = 1.0
    result = compute.transform_fitted_beta(
        values,
        1900,
        1900,
        1902,
        _MONTHLY,
        np.full(12, np.nan),
        np.full(12, np.nan),
        np.full(12, 0.25),
        np.full(12, 0.25),
        output_scale="probability",
    )
    np.testing.assert_array_equal(result[0], 0.25)
    np.testing.assert_array_equal(result[1], 0.75)
    assert np.all(np.isnan(result[2]))


@pytest.mark.parametrize("invalid", [-0.1, 1.1])
@pytest.mark.parametrize("spatial", [False, True])
def test_mean_aggregation_does_not_hide_out_of_support_source_values(invalid: float, spatial: bool) -> None:
    """Reject a bad source value even when every windowed mean is within [0, 1]."""
    values = np.full(480, 0.5)
    values[10] = invalid
    if spatial:
        values = values[:, np.newaxis, np.newaxis]
    with pytest.raises(InvalidArgumentError, match="only values in"):
        indices.standardized_index(
            values,
            scale=2,
            distribution=indices.Distribution.beta,
            data_start_year=1900,
            calibration_year_initial=1900,
            calibration_year_final=1939,
            periodicity=_MONTHLY,
            aggregation="mean",
            spatial_time_major=spatial,
        )


def test_a_time_major_block_matches_the_separate_series() -> None:
    """Cell axes broadcast through the beta fit and transform."""
    first = _bounded_monthly(years=40, seed=1)
    second = _bounded_monthly(years=40, seed=2)
    # a time-major block is (time, *cells), so the two series are the cell axis
    block = np.stack([first.ravel(), second.ravel()], axis=1)[:, :, np.newaxis]
    arguments = {
        "scale": 1,
        "distribution": indices.Distribution.beta,
        "data_start_year": 1900,
        "calibration_year_initial": 1900,
        "calibration_year_final": 1939,
        "periodicity": _MONTHLY,
        "aggregation": "mean",
    }

    standardized = indices.standardized_index(block, spatial_time_major=True, **arguments)
    assert standardized.shape == block.shape
    for cell, series in enumerate((first, second)):
        np.testing.assert_allclose(
            standardized[:, cell, 0],
            indices.standardized_index(series.ravel(), **arguments),
            rtol=0,
            atol=1e-12,
        )


def test_the_display_name_and_a_daily_scale_of_one() -> None:
    """The enum name and the unscaled daily layout are both wired."""
    assert indices.Distribution.beta.display_name == "beta"

    values = np.random.default_rng(6).beta(2.0, 5.0, size=(10, 366))
    standardized = indices.standardized_index(
        values.ravel(),
        scale=1,
        distribution=indices.Distribution.beta,
        data_start_year=1900,
        calibration_year_initial=1900,
        calibration_year_final=1909,
        periodicity=_DAILY,
        aggregation="mean",
    ).reshape(values.shape)

    assert standardized.shape == values.shape
    assert not np.any(np.isnan(standardized))


def test_the_mixture_matches_an_independently_computed_probability() -> None:
    """One expected score comes from the closed-form Beta(2, 5) CDF, not from the code."""
    values = np.full((2, 12), 0.5)
    ones = np.ones(12)

    standardized = compute.transform_fitted_beta(
        values, 1900, 1900, 1901, _MONTHLY, ones * 2.0, ones * 5.0, ones * 0.5, ones * 0.25
    )

    # F(0.5) for Beta(2, 5) is 1 - (1 - 0.5)^5 * (1 + 5 * 0.5) = 0.890625, so
    # p = 0.5 + (1 - 0.5 - 0.25) * 0.890625 = 0.72265625 and the standard normal
    # quantile of that probability is 0.5907506580628188
    assert standardized[0, 0] == pytest.approx(0.5907506580628188, rel=0, abs=1e-15)


def test_supplied_parameters_are_validated_for_all_missing_values() -> None:
    """A mis-shaped or invalid supplied set is rejected even when no value carries data (#1389)."""
    all_nans = np.full((40, 12), np.nan)
    ones = np.ones(12)

    with pytest.raises(ValueError, match="does not broadcast"):
        compute.transform_fitted_beta(all_nans, 1981, 1981, 2010, _MONTHLY, np.ones(11) * 2.0, np.ones(11) * 5.0)

    with pytest.raises(ValueError, match="must be finite and positive"):
        compute.transform_fitted_beta(all_nans, 1981, 1981, 2010, _MONTHLY, ones * -1.0, ones * 5.0)

    # an all-missing input returns before resolution, so only the supplied set itself can reject the pair
    with pytest.raises(ValueError, match="must not sum above 1"):
        compute.transform_fitted_beta(
            all_nans, 1981, 1981, 2010, _MONTHLY, ones * 2.0, ones * 5.0, ones * 0.7, ones * 0.7
        )
