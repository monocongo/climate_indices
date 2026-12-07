"""Tests for sample L-moments, the GLO, GEV and Pearson III estimators, and their CDFs.

Oracles are closed forms, exact rational arithmetic, ``scipy.stats``, numerical quadrature and
this library's own Pearson III zero-mass fit only (clean-room rule, #1744).
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable
from fractions import Fraction
from itertools import combinations
from math import pi, sqrt
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from scipy import integrate, special, stats

from climate_indices import compute, lmoments


@pytest.mark.parametrize("fitter", [lmoments.fit, lmoments.fit_glo, lmoments.fit_gev])
def test_scalar_fit_excludes_masked_observations(fitter: Callable[[np.ndarray], dict[str, float]]) -> None:
    sample = np.ma.array(np.arange(60, dtype=float), mask=np.isin(np.arange(60), [0, 7, 59]))
    sample[11] = np.nan
    expected = fitter(sample.filled(np.nan))

    assert fitter(sample) == pytest.approx(expected)
    np.testing.assert_array_equal(sample.mask, np.isin(np.arange(60), [0, 7, 59]))


@pytest.mark.parametrize("fitter", [lmoments.fit, lmoments.fit_glo, lmoments.fit_gev])
@pytest.mark.parametrize("valid_count", [0, 3])
def test_scalar_fit_minimum_excludes_masked_observations(
    fitter: Callable[[np.ndarray], dict[str, float]], valid_count: int
) -> None:
    sample = np.ma.array(np.arange(60), mask=np.arange(60) >= valid_count)
    with pytest.raises(ValueError, match=f"{valid_count} non-NaN values found"):
        fitter(sample)


@pytest.mark.parametrize("fitter", [lmoments.fit, lmoments.fit_glo, lmoments.fit_gev])
@pytest.mark.parametrize("shape", [(6, 1), (6, 2)])
def test_scalar_fit_rejects_spatial_blocks(
    fitter: Callable[[np.ndarray], dict[str, float]], shape: tuple[int, int]
) -> None:
    with pytest.raises(ValueError, match="Expected one-dimensional timeseries"):
        fitter(np.ones(shape))


@pytest.mark.parametrize("fitter", [lmoments.fit, lmoments.fit_glo, lmoments.fit_gev])
@pytest.mark.parametrize("constant", [990.1, -3.3])
def test_constant_sample_is_invalid(fitter: Callable[[np.ndarray], dict[str, float]], constant: float) -> None:
    """A constant sample has a zero L-scale; the float residue of a non-integer value is not spread."""
    assert np.isnan(lmoments.samlmu(np.full(30, constant))).all()
    with pytest.raises(ValueError, match="invalid L-moments"):
        fitter(np.full(30, constant))


@pytest.mark.parametrize("fitter", [lmoments.fit, lmoments.fit_glo, lmoments.fit_gev])
def test_non_finite_observations_are_invalid(fitter: Callable[[np.ndarray], dict[str, float]]) -> None:
    """An infinite observation, or a moment that overflowed, has no usable L-moments."""
    for sample in (np.full(30, np.inf), np.array([0.0, 1e307, 2e307, 1e308])):
        assert np.isnan(lmoments.samlmu(sample)).all()
        with pytest.raises(ValueError, match="invalid L-moments"):
            fitter(sample)
    assert not lmoments.fit_gev_spatial(np.full((30, 1), np.inf))[3].any()


def test_constant_cells_are_invalid_spatially() -> None:
    """A constant cell is marked invalid, and its varying neighbors are still fitted."""
    values = np.full((30, 3), 990.1)
    values[:, 1] = np.arange(30.0)
    moments = lmoments.samlmu(values)
    assert np.isnan(moments[:, [0, 2]]).all()
    assert moments[1, 1] > 0.0
    np.testing.assert_array_equal(lmoments.fit_spatial(values)[3], [False, True, False])


def test_samlmu_ignores_masks_on_the_block_path() -> None:
    """A masked observation is dropped column by column, exactly as a NaN is."""
    block = _ragged_block()
    mask = block > 5.0
    masked = np.ma.masked_array(block, mask=mask)
    expected = np.stack([lmoments.samlmu(block[~mask[:, column], column]) for column in range(block.shape[1])], axis=1)
    np.testing.assert_array_equal(lmoments.samlmu(masked), expected)


def test_an_underflowed_gev_scale_is_unfit() -> None:
    """A GEV scale that underflows to zero is invalid, as origin/main reported it."""
    sample = np.array([0.0, 1e-270 * (1.0 - 1e-15), 1e-270, 1e-270])
    l1, l2, t3 = lmoments.samlmu(sample)
    assert l2 > 0.0
    assert abs(t3) < 1.0
    assert lmoments.pelgev(l1, l2, t3)[1] == 0.0
    with pytest.raises(ValueError, match="invalid L-moments"):
        lmoments.fit_gev(sample)
    assert not lmoments.fit_gev_spatial(sample[:, None])[3].any()


def _gamma_ratio(alpha: float) -> float:
    """gamma(alpha) / gamma(alpha + 0.5) from its asymptotic series (DLMF 5.11.13).

    Six terms leave a truncation error below 1e-16 for alpha >= 1e3, and the series
    never subtracts two large numbers, so it is an independent reference for the
    large-alpha (near-zero skew) fits.
    """
    coefficients = (1.0, 1 / 8, 1 / 128, -5 / 1024, -21 / 32768, 399 / 262144)
    return sum(c / alpha**k for k, c in enumerate(coefficients)) / sqrt(alpha)


@pytest.mark.parametrize("tau3", [1e-3, -1e-4, 1e-5, 2e-6])
def test_pearson3_scale_is_accurate_for_near_zero_skew(tau3: float) -> None:
    # a small L-skewness gives alpha between ~1e5 and ~3e10, where the former
    # exp(gammaln(alpha) - gammaln(alpha + 0.5)) lost up to 1e-4 relative accuracy
    second_lmoment = 2.5

    single = lmoments.pelpe3(10.0, second_lmoment, tau3)
    spatial = lmoments.pelpe3(np.full(2, 10.0), np.full(2, second_lmoment), np.array([tau3, 0.4]))

    loc, scale, skew = single
    assert loc == 10.0
    assert np.sign(skew) == np.sign(tau3)
    alpha = 4.0 / skew**2
    expected = sqrt(pi) * second_lmoment * sqrt(alpha) * _gamma_ratio(alpha)
    assert scale == pytest.approx(expected, rel=1e-13)
    assert [item[0] for item in spatial] == list(single)


def test_pearson3_start_shape_switches_at_the_rust_kernel_cutoff() -> None:
    """The rational start switches at 0.333333333, the cutoff the Rust kernel also applies.

    Both backends use the start only to bracket the root, so the window between
    0.333333333 and 1/3 (3e-10 wide, where the branches differ by about 1e-5 relative)
    shows up only when a root solve fails; the literal still has to match.
    """
    just_below_third = np.nextafter(1.0 / 3.0, 0.0)
    assert 0.333333333 < just_below_third < 1.0 / 3.0
    assert lmoments._pe3_start_shape(np.array([just_below_third]))[0] == pytest.approx(0.9999708654420393)
    rust = (Path(__file__).parents[1] / "crates/climate-indices/src/pearson.rs").read_text(encoding="utf-8")
    assert "t3 < 0.333_333_333" in rust


def _brute_force_lmoments(sample: np.ndarray) -> list[float]:
    """(l1, l2, t3) of one series, summing the probability-weighted moments term by term."""
    ordered = sorted(sample[~np.isnan(sample)])
    n = len(ordered)
    b0 = sum(ordered) / n
    b1 = sum((i - 1) * x for i, x in enumerate(ordered, 1)) / (n * (n - 1))
    b2 = sum((i - 1) * (i - 2) * x for i, x in enumerate(ordered, 1)) / (n * (n - 1) * (n - 2))
    l2 = 2 * b1 - b0
    return [b0, l2, (6 * b2 - 6 * b1 + b0) / l2]


def _ragged_block() -> np.ndarray:
    """(time, cells) data whose columns hold different numbers of NaNs."""
    rng = np.random.default_rng(3)
    block = rng.gamma(2.0, 15.0, (40, 6)) - 10.0
    for column, missing in enumerate((0, 1, 7, 20, 36)):
        block[rng.choice(40, missing, replace=False), column] = np.nan
    block[:, 5] = np.nan
    return block


@pytest.mark.parametrize("column", range(5))
def test_samlmu_matches_the_brute_force_reference(column: int) -> None:
    sample = _ragged_block()[:, column]
    np.testing.assert_allclose(lmoments.samlmu(sample), _brute_force_lmoments(sample), rtol=1e-12)


@pytest.mark.skipif(not hasattr(stats, "lmoment"), reason="SciPy has no stats.lmoment")
@pytest.mark.parametrize("column", range(5))
def test_samlmu_matches_scipy(column: int) -> None:
    sample = _ragged_block()[:, column]
    # standardized L-moments: the third entry is already t3
    expected = stats.lmoment(sample[~np.isnan(sample)], order=[1, 2, 3])
    np.testing.assert_allclose(lmoments.samlmu(sample), expected, rtol=1e-12)


def test_samlmu_columns_match_one_dimensional_calls() -> None:
    block = _ragged_block()
    expected = np.stack([lmoments.samlmu(block[:, i]) for i in range(block.shape[1])], axis=1)
    np.testing.assert_array_equal(lmoments.samlmu(block), expected)
    np.testing.assert_array_equal(lmoments.samlmu(block.reshape(40, 2, 3)), lmoments.samlmu(block).reshape(3, 2, 3))


def test_samlmu_preserves_small_spread_after_a_location_shift() -> None:
    sample = np.array([0.0, 1.0, 2.0, 8.0, np.nan])
    offset = 1e15
    moments = lmoments.samlmu(np.stack([sample, offset + sample], axis=1))
    assert moments[0, 1] == offset + moments[0, 0]
    np.testing.assert_allclose(moments[1:, 1], [25.0 / 12.0, 0.6], rtol=1e-14)


def test_samlmu_keeps_representable_moments_for_large_signed_samples() -> None:
    sample = np.array([-1e308, 0.0, 1e307, 1e307])
    expected = [-2e307, (17.0 / 6.0) * 1e307, -15.0 / 17.0]
    np.testing.assert_allclose(lmoments.samlmu(sample), expected, rtol=1e-14)


def _glo(loc: float, scale: float, shape: float) -> stats.distributions.rv_frozen:
    """The SciPy frozen distribution of GLO(loc, scale, shape) for shape < 0, or shape = 0."""
    if shape == 0.0:
        return stats.logistic(loc=loc, scale=scale)
    assert shape < 0.0
    return stats.fisk(c=-1.0 / shape, loc=loc + scale / shape, scale=-scale / shape)


def _glo_ppf(probability: np.ndarray, loc: float, scale: float, shape: float) -> np.ndarray:
    """GLO quantiles; a positive shape is the reflection of a negative one."""
    if shape > 0.0:
        return -_glo(-loc, scale, -shape).isf(probability)
    return _glo(loc, scale, shape).ppf(probability)


def _glo_cdf(x: np.ndarray, loc: float, scale: float, shape: float) -> np.ndarray:
    if shape > 0.0:
        return _glo(-loc, scale, -shape).sf(-x)
    return _glo(loc, scale, shape).cdf(x)


@pytest.mark.parametrize("estimator", [lmoments.pelglo, lmoments.pelgev, lmoments.pelpe3])
def test_a_column_is_estimated_as_it_is_alone(estimator: Callable[..., tuple]) -> None:
    """The iterative solves leave a column's result independent of its neighbors."""
    tau3 = np.array([-0.999999, -0.4, 1e-6, 0.02, 0.3, 0.9, np.nan])
    block = np.stack(estimator(1.0, 1.0, tau3))
    alone = np.stack([np.stack(estimator(1.0, 1.0, value)) for value in tau3], axis=1)
    np.testing.assert_array_equal(block, alone)


@pytest.mark.parametrize("shape", [-0.3, -0.1, 0.1, 0.3])
def test_glo_recovery(shape: float) -> None:
    rng = np.random.default_rng(101)
    sample = _glo_ppf(rng.uniform(size=400_000), 12.0, 3.0, shape)
    np.testing.assert_allclose(lmoments.pelglo(*lmoments.samlmu(sample)), (12.0, 3.0, shape), rtol=0.02)


@pytest.mark.parametrize("shape", [-0.25, -0.1, 0.1, 0.4])
def test_gev_recovery(shape: float) -> None:
    sample = stats.genextreme.rvs(shape, loc=12.0, scale=3.0, size=400_000, random_state=102)
    np.testing.assert_allclose(lmoments.pelgev(*lmoments.samlmu(sample)), (12.0, 3.0, shape), rtol=0.03)


@pytest.mark.parametrize("skew", [-2.0, -0.5, 0.5, 2.0])
def test_pe3_recovery(skew: float) -> None:
    sample = stats.pearson3.rvs(skew, loc=12.0, scale=3.0, size=400_000, random_state=103)
    np.testing.assert_allclose(lmoments.pelpe3(*lmoments.samlmu(sample)), (12.0, 3.0, skew), rtol=0.03)


def _population_lmoments(quantile: Callable[[float], float]) -> tuple[float, float, float]:
    """(l1, l2, t3) by quadrature of x(F) against the shifted Legendre polynomials."""
    polynomials = (lambda f: 1.0, lambda f: 2.0 * f - 1.0, lambda f: 6.0 * f**2 - 6.0 * f + 1.0)
    moments = []
    for polynomial in polynomials:

        def integrand(f: float, weight: Callable[[float], float] = polynomial) -> float:
            return quantile(f) * weight(f)

        pieces = (
            integrate.quad(integrand, lower, upper, epsabs=1e-14, epsrel=1e-14, limit=500)
            for lower, upper in ((0.0, 0.5), (0.5, 1.0))
        )
        moments.append(sum(piece[0] for piece in pieces))
    return moments[0], moments[1], moments[2] / moments[1]


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
@pytest.mark.parametrize("shape", [-0.4, -0.15, 0.0, 0.15, 0.4])
def test_glo_round_trip(shape: float) -> None:
    moments = _population_lmoments(lambda f: _glo_ppf(f, 10.0, 3.0, shape))
    np.testing.assert_allclose(lmoments.pelglo(*moments), (10.0, 3.0, shape), rtol=0, atol=1e-9)


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
@pytest.mark.parametrize("shape", [-0.4, -0.15, 0.0, 0.15, 0.4, 1.5])
def test_gev_round_trip(shape: float) -> None:
    moments = _population_lmoments(lambda f: stats.genextreme.ppf(f, shape, loc=10.0, scale=3.0))
    np.testing.assert_allclose(lmoments.pelgev(*moments), (10.0, 3.0, shape), rtol=0, atol=1e-9)


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
@pytest.mark.parametrize("skew", [-4.0, -2.0, -0.5, -0.05, 0.0, 0.05, 0.5, 2.0, 4.0])
def test_pe3_round_trip(skew: float) -> None:
    moments = _population_lmoments(lambda f: stats.pearson3.ppf(f, skew, loc=10.0, scale=3.0))
    np.testing.assert_allclose(lmoments.pelpe3(*moments), (10.0, 3.0, skew), rtol=0, atol=1e-8)


@pytest.mark.parametrize("tau3", [1e-7, 1e-3, 0.0103, 0.0104, 0.2, 0.3333, 0.3334, 0.8, 0.999, 0.999999])
def test_pe3_shape_satisfies_the_exact_relation(tau3: float) -> None:
    alpha = 4.0 / lmoments.pelpe3(0.0, 1.0, tau3)[2] ** 2
    if alpha < 2000.0:  # betainc is not accurate enough to check larger shapes
        assert 6.0 * special.betainc(alpha, 2.0 * alpha, 1.0 / 3.0) - 3.0 == pytest.approx(tau3, rel=1e-10)
    else:
        assert tau3 == pytest.approx((1.0 + 11.0 / 216.0 / alpha) / sqrt(3.0 * pi * alpha), rel=1e-8)


@pytest.mark.parametrize(
    ("tau3", "shape", "rtol"),
    [
        # gamma shapes at these exact doubles, inverted from mpmath.betainc at 90 digits
        (1.0 - 1e-14, 3.603854816791824e-15, 1e-13),
        (1.0 - 5e-9, 1.8033688004022693e-09, 1e-13),
        (1.0 - 2e-8, 7.213475364663753e-09, 1e-13),
        (0.999999989, 3.9674114199818634e-09, 1e-13),
        (1.0 - 1e-6, 3.606741702725543e-07, 1e-13),
        (0.99998, 7.213639224029007e-06, 1e-13),
        (0.99901, 0.0003574693624553919, 1e-13),
        # the root side of the series switch at 1 - tau_3 = 1e-3, where betainc cancels
        (0.99899, 0.00036469926770507383, 1e-11),
    ],
)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_pe3_shape_near_unit_l_skewness_matches_high_precision(
    tau3: float, shape: float, rtol: float, sign: float
) -> None:
    _, sigma, skew = lmoments.pelpe3(0.0, 1.0, sign * tau3)
    assert 4.0 / skew**2 == pytest.approx(shape, rel=rtol, abs=0.0)
    assert np.sign(skew) == sign
    # the scale factor of both backends, from the reference shape rather than the fitted one
    assert sigma == pytest.approx(sqrt(pi) * sqrt(shape) / special.poch(shape, 0.5), rel=rtol, abs=0.0)


def test_pe3_series_constants_match_the_rust_kernel() -> None:
    """The switch and the six series coefficients are the same doubles in both backends.

    Parity holds them only to 1e-10; the documented bit-identity of the skewness needs the
    literals themselves to match, so a one-sided edit must fail here.
    """
    rust = (Path(__file__).parents[1] / "crates/climate-indices/src/pearson.rs").read_text(encoding="utf-8")
    switch = re.search(r"const SERIES_GAP: f64 = (.*?);", rust)
    assert switch is not None
    assert float(switch.group(1)) == lmoments._PE3_SERIES_GAP
    table = re.search(r"const SERIES_COEFFICIENTS: \[f64; 6\] = \[(.*?)\];", rust, re.DOTALL)
    assert table is not None
    literals = tuple(float(value.replace("_", "")) for value in re.findall(r"0\.\d[\d_]*", table.group(1)))
    assert literals == lmoments._PE3_SERIES_COEFFICIENTS


def test_pe3_gamma_shape_keeps_the_rational_start_when_the_root_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed solve keeps the rational start, the fallback the Rust kernel's `unwrap_or` also uses."""

    class _Failed:
        success = False
        x = np.nan

    monkeypatch.setattr(lmoments.elementwise, "find_root", lambda *args, **kwargs: _Failed())
    tau3 = 0.2
    start = lmoments._pe3_start_shape(np.array([tau3]))[0]

    assert lmoments.pelpe3(0.0, 1.0, tau3)[2] == pytest.approx(2.0 / sqrt(start), rel=1e-15)


def test_pe3_scale_does_not_overflow_when_the_final_value_fits() -> None:
    l2 = 1e303
    _, sigma, _ = lmoments.pelpe3(0.0, l2, 1e-7)
    assert sigma == pytest.approx(sqrt(pi) * l2, rel=1e-12)


_CDF_GRID = np.linspace(-15.0, 35.0, 201)


@pytest.mark.parametrize("shape", [-0.6, -0.2, -1e-6, 0.0, 1e-6, 0.2, 0.6])
def test_cdfglo_matches_the_scipy_mapping(shape: float) -> None:
    expected = _glo_cdf(_CDF_GRID, 10.0, 3.0, shape)
    # fisk with a huge c loses digits to its large offset, so tiny shapes get a looser bound
    tolerance = 1e-8 if abs(shape) == 1e-6 else 1e-12
    np.testing.assert_allclose(lmoments.cdfglo(_CDF_GRID, 10.0, 3.0, shape), expected, rtol=0, atol=tolerance)


@pytest.mark.parametrize("shape", [-0.6, -0.2, -1e-6, 0.0, 1e-6, 0.2, 0.6])
def test_cdfgev_matches_scipy(shape: float) -> None:
    expected = stats.genextreme.cdf(_CDF_GRID, shape, loc=10.0, scale=3.0)
    np.testing.assert_allclose(lmoments.cdfgev(_CDF_GRID, 10.0, 3.0, shape), expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("skew", [-2.0, -0.3, 0.0, 0.3, 2.0])
def test_cdfpe3_matches_the_gamma_closed_form(skew: float) -> None:
    mean, deviation = 10.0, 3.0
    if skew == 0.0:
        expected = special.ndtr((_CDF_GRID - mean) / deviation)
    else:
        alpha, beta = 4.0 / skew**2, deviation * abs(skew) / 2.0
        reduced = np.maximum((_CDF_GRID - (mean - 2.0 * deviation / skew)) * np.sign(skew) / beta, 0.0)
        expected = special.gammainc(alpha, reduced) if skew > 0 else special.gammaincc(alpha, reduced)
    np.testing.assert_allclose(lmoments.cdfpe3(_CDF_GRID, mean, deviation, skew), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("cdf", [lmoments.cdfglo, lmoments.cdfgev, lmoments.cdfpe3])
def test_cdfs_propagate_nan(cdf: Callable[..., np.ndarray]) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(cdf(1.0, np.nan, 1.0, 0.1))
        assert np.isnan(cdf(np.nan, 0.0, 1.0, 0.1))


def test_cdfpe3_rejects_non_positive_scales_without_warnings() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = lmoments.cdfpe3(1.0, 0.0, [0.0, -1.0, 1.0], 1.0)
    np.testing.assert_allclose(actual, [np.nan, np.nan, stats.pearson3.cdf(1.0, 1.0)])


_ESTIMATORS = [lmoments.pelglo, lmoments.pelgev, lmoments.pelpe3]


def test_degenerate_columns_are_nan_without_warnings() -> None:
    columns = np.full((30, 5), np.nan)
    columns[:, 1] = 990.1  # constant
    columns[:3, 2] = [1.0, 2.0, 5.0]  # n < 4
    columns[:, 3] = np.append(np.zeros(29), 1.0)  # t3 = 1
    columns[:, 4] = np.arange(30.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        moments = lmoments.samlmu(columns)
        assert np.isnan(moments[:, :3]).all()
        assert moments[2, 3] == pytest.approx(1.0)
        assert np.isnan(lmoments.samlmu(columns[:0])).all()
        assert np.isnan(lmoments.samlmu(columns[:, 0])).all()
        for estimator in _ESTIMATORS:
            parameters = np.stack(estimator(*moments))
            assert np.isnan(parameters[:, :3]).all()
            assert np.isfinite(parameters[:, 4]).all()


@pytest.mark.parametrize("estimator", _ESTIMATORS)
@pytest.mark.parametrize("tau3", [-1.5, -1.0, 1.0, 1.5, np.nan])
def test_unusable_l_skewness_is_nan(estimator: Callable[..., tuple], tau3: float) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(estimator(1.0, 1.0, tau3)).all()
        assert np.isnan(estimator(1.0, 0.0, 0.1)).all()


@pytest.mark.parametrize("estimator", _ESTIMATORS)
@pytest.mark.parametrize("tau3", [1.0 - 1e-6, 1.0 - 1e-12, np.nextafter(1.0, 0.0)])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_l_skewness_near_the_limit_is_finite(estimator: Callable[..., tuple], tau3: float, sign: float) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isfinite(estimator(1.0, 1.0, sign * tau3)).all()


@pytest.mark.parametrize("offset", [-1e-9, -1e-13, 0.0, 1e-13, 1e-9])
def test_estimators_are_continuous_at_their_limits(offset: float) -> None:
    """GLO k -> 0, GEV k -> 0 and PE3 t3 -> 0 approach the logistic, Gumbel and normal fits."""
    gumbel_tau3 = 2.0 * np.log(3.0) / np.log(2.0) - 3.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        glo = lmoments.pelglo(5.0, 1.5, offset)
        gev = lmoments.pelgev(5.0, 1.5, gumbel_tau3 + offset)
        pe3 = lmoments.pelpe3(5.0, 1.5, offset)
    scale = 1.5 / np.log(2.0)
    np.testing.assert_allclose(glo, (5.0, 1.5, 0.0), rtol=0, atol=1e-8)
    np.testing.assert_allclose(gev, (5.0 - np.euler_gamma * scale, scale, 0.0), rtol=0, atol=1e-8)
    np.testing.assert_allclose(pe3, (5.0, 1.5 * sqrt(pi), 0.0), rtol=0, atol=1e-8)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_glo_scale_near_unit_shape(sign: float) -> None:
    tau3 = sign * np.nextafter(1.0, 0.0)
    _, scale, _ = lmoments.pelglo(0.0, 1.0, tau3)
    # As abs(k) approaches one, sin(pi*k) / (pi*k) approaches (1 - abs(k)) / abs(k).
    assert scale == pytest.approx((1.0 - abs(tau3)) / abs(tau3), rel=1e-14, abs=0.0)


def test_gev_shape_preserves_the_l_skewness_gap_near_minus_one() -> None:
    tau3 = np.nextafter(-1.0, 0.0)
    _, _, shape = lmoments.pelgev(0.0, 1.0, tau3)
    gap = 2.0 * (2.0**-shape - 3.0**-shape) / (1.0 - 2.0**-shape)
    assert gap == pytest.approx(1.0 + tau3, rel=1e-12, abs=0.0)


def test_gev_shape_near_positive_unit_l_skewness_stays_above_minus_one() -> None:
    tau3 = np.nextafter(1.0, 0.0)
    # The limiting slope of t3(k) at k = -1 is 2*(4*ln(2) - 3*ln(3)).
    expected = -1.0 + (1.0 - tau3) / (2.0 * (3.0 * np.log(3.0) - 4.0 * np.log(2.0)))
    assert lmoments.pelgev(0.0, 1.0, tau3)[2] == expected


def test_pe3_shape_near_unit_l_skewness() -> None:
    tau3 = 1.0 - 1e-14
    skew = lmoments.pelpe3(0.0, 1.0, tau3)[2]
    # Integrate the first-order coefficient of 1 - tau3 at gamma shape zero.
    slope = 4.0 * integrate.quad(lambda u: 1.0 / (u * (1.0 - u)), 1.0 / 3.0, 0.5)[0]
    assert 4.0 / skew**2 == pytest.approx((1.0 - tau3) / slope, rel=1e-10, abs=0.0)


@pytest.mark.parametrize("cdf", [lmoments.cdfglo, lmoments.cdfgev])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_cdf_near_zero_shape_when_the_log_argument_underflows(
    cdf: Callable[..., np.ndarray | np.float64], sign: float
) -> None:
    shape = sign * np.nextafter(0.0, 1.0)
    assert cdf(0.25, 0.0, 1.0, shape) == cdf(0.25, 0.0, 1.0, 0.0)


def test_cdfs_standardize_finite_values_whose_difference_overflows() -> None:
    x, xi, alpha, shape = 1e308, -1e308, 1e308, -0.5
    assert lmoments.cdfglo(x, xi, alpha, shape) == pytest.approx(0.8)
    assert lmoments.cdfgev(x, xi, alpha, shape) == pytest.approx(np.exp(-0.25))


@pytest.mark.parametrize("cdf", [lmoments.cdfglo, lmoments.cdfgev])
def test_cdfs_keep_infinite_endpoints_at_small_scales(cdf: Callable[..., np.ndarray | np.float64]) -> None:
    np.testing.assert_array_equal(cdf([-np.inf, np.inf], 1.0, 1e-320, 0.0), [0.0, 1.0])


def test_fits_use_the_refined_pearson3_shape() -> None:
    sample = np.random.default_rng(1).gamma(5.0, 30.0, 60)
    expected = np.stack(lmoments.pelpe3(*lmoments._raw_moments(sample)[1:]))

    np.testing.assert_array_equal(np.stack(lmoments.fit_spatial(sample[:, None])[:3])[:, 0], expected)
    assert list(lmoments.fit(sample).values()) == list(expected)

    # the fit route reports the root of the exact relation, not the rational start
    alpha = 4.0 / lmoments.fit(sample)["skew"] ** 2
    tau3 = abs(lmoments.samlmu(sample)[2])
    assert 6.0 * special.betainc(alpha, 2.0 * alpha, 1.0 / 3.0) - 3.0 == pytest.approx(tau3, rel=1e-10)


@pytest.mark.parametrize(("bump", "normal"), [(3e-6, True), (2e-5, False)])
def test_fit_takes_the_normal_limit_up_to_its_cutoff(bump: float, normal: bool) -> None:
    # raising the largest of 1..60 by b gives t3 of about 1.64e-3 b, either side of 1e-8
    sample = np.arange(1.0, 61.0)
    sample[-1] += bump
    tau3 = abs(lmoments.samlmu(sample)[2])
    assert bool(tau3 <= lmoments._PE3_NORMAL_LIMIT) is normal

    skew = lmoments.fit(sample)["skew"]
    assert np.isfinite(skew)
    assert (skew == 0.0) is normal


@pytest.mark.parametrize(("bump", "zeroed"), [(3e-4, True), (2e-3, False)])
def test_fit_glo_zeroes_a_negligible_shape(bump: float, zeroed: bool) -> None:
    # abs(t3) <= 1e-6 is the plain logistic, the cutoff the Rust fitter and the
    # log-logistic transforms apply; just above it the shape is kept
    sample = np.arange(1.0, 61.0)
    sample[-1] += bump
    l1, l2, t3 = lmoments.samlmu(sample)
    assert bool(abs(t3) <= 1e-6) is zeroed

    fitted = lmoments.fit_glo(sample)
    locs, scales, shapes, valid = lmoments.fit_glo_spatial(sample[:, None])
    assert valid.all()
    assert tuple(fitted.values()) == pytest.approx((locs[0], scales[0], shapes[0]))
    if zeroed:
        assert fitted == {"loc": l1, "scale": l2, "shape": 0.0}
    else:
        assert fitted["shape"] == pytest.approx(-t3)
    # the public estimator keeps the shape either way
    assert lmoments.pelglo(l1, l2, t3)[2] == -t3


def _partial_pwm(sample: list[float], threshold: float, order: int) -> Fraction:
    """Partial PWM as a U-statistic: the censored maximum of every subset of order + 1 values."""
    maxima = [max(subset) for subset in combinations(sample, order + 1)]
    return sum((Fraction(x) for x in maxima if x > threshold), Fraction(0)) / ((order + 1) * len(maxima))


@pytest.mark.parametrize(
    ("sample", "threshold"),
    [
        ([-5.0, -3.0, -1.0, 2.0, 6.0], -4.0),  # negative threshold, negative values survive it
        ([-9.0, -7.0, -4.0, -2.0, -1.0], -8.0),  # every value negative
        ([-9.0, -7.0, -4.0, -2.0, -1.0], -3.0),  # the zeros rank above the survivors: partial l2 < 0
        ([0.0, 0.0, 0.0, 1.5, 2.0, 7.0, 9.0], 0.0),  # zero-heavy
        ([1.0, 2.0, 2.0, 3.0, 5.0, 8.0], 2.0),  # ties at the threshold
        ([1e6 + 0.25, 1e6 + 0.5, 1e6 + 1.0, 1e6 + 2.0, 1e6 + 4.0], 1e6 + 0.25),  # large location
    ],
)
def test_censored_moments_match_exact_arithmetic(sample: list[float], threshold: float) -> None:
    b0, b1, b2 = (_partial_pwm(sample, threshold, order) for order in range(3))
    l2 = 2 * b1 - b0
    expected = [float(b0), float(l2), float((6 * b2 - 6 * b1 + b0) / l2)]

    shuffled = np.array([np.nan, *sample[::-1]])
    # one sample has an exact t3 of zero, which needs an absolute floor above a few ulps
    np.testing.assert_allclose(lmoments.samlmu_censored(shuffled, threshold), expected, rtol=1e-12, atol=1e-14)


def test_censored_moments_are_unbiased_for_the_population_partial_moments() -> None:
    parent = stats.gamma(2.0, scale=15.0)
    threshold = 10.0
    betas = [
        integrate.quad(lambda f, r=r: parent.ppf(f) * f**r, parent.cdf(threshold), 1.0, limit=500)[0] for r in range(3)
    ]
    expected = (betas[0], 2.0 * betas[1] - betas[0], 6.0 * betas[2] - 6.0 * betas[1] + betas[0])

    samples = parent.rvs((12, 100_000), random_state=104)
    l1, l2, t3 = lmoments.samlmu_censored(samples, threshold)
    # the first three partial L-moments are linear in the unbiased b'_r; t3 itself is a ratio
    for estimate, population in zip((l1, l2, t3 * l2), expected, strict=True):
        assert abs(estimate.mean() - population) < 4.0 * estimate.std() / sqrt(estimate.size)


@pytest.mark.parametrize("threshold", [-11.0, -1e3])
def test_censored_moments_equal_samlmu_when_nothing_is_censored(threshold: float) -> None:
    block = _ragged_block()
    np.testing.assert_array_equal(lmoments.samlmu_censored(block, threshold), lmoments.samlmu(block))


def test_censored_moments_screen_unusable_columns() -> None:
    block = np.column_stack(
        [
            np.arange(8.0),  # every value censored at 10
            [11.0, 12.0, 13.0, *[np.nan] * 5],  # fewer than four values
            np.full(8, np.nan),
            [*np.arange(7.0) + 11.0, np.inf],
            np.full(8, 990.1),  # constant, nothing censored
            [*np.zeros(4), *np.full(4, 990.1)],  # constant above the threshold: the mass gives spread
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        moments = lmoments.samlmu_censored(block, 10.0)

    assert np.isnan(moments[:, :5]).all()
    assert np.isfinite(moments[:, 5]).all()


def test_censored_moments_work_column_by_column_on_any_shape() -> None:
    block = _ragged_block()
    expected = np.stack([lmoments.samlmu_censored(block[:, i], 5.0) for i in range(block.shape[1])], axis=1)
    masked = np.ma.array(np.where(np.isnan(block), -7.0, block), mask=np.isnan(block))

    np.testing.assert_array_equal(lmoments.samlmu_censored(block, 5.0), expected)
    np.testing.assert_array_equal(lmoments.samlmu_censored(masked, 5.0), expected)
    np.testing.assert_array_equal(lmoments.samlmu_censored(block.reshape(40, 2, 3), 5.0), expected.reshape(3, 2, 3))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_censored_moments_censor_ties_at_a_decimal_threshold(dtype: type[np.floating]) -> None:
    # float32(0.1) exceeds the float64 0.1, yet it is a value recorded at the threshold
    values = np.array([0.1, 0.1, 0.1, 1.0, 2.0, 5.0], dtype=dtype)
    np.testing.assert_array_equal(lmoments.samlmu_censored(values, 0.1), lmoments.samlmu_censored(values, 0.5))


def test_censored_moments_screen_an_infinite_observation() -> None:
    sample = np.concatenate([[1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0]])
    for infinity in (-np.inf, np.inf):
        with_infinity = np.append(sample, infinity)
        assert np.isnan(lmoments.samlmu(with_infinity)).all()
        assert np.isnan(lmoments.samlmu_censored(with_infinity, 0.0)).all()


@pytest.mark.parametrize("threshold", [np.nan, np.inf, -np.inf])
def test_censored_moments_reject_a_non_finite_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        lmoments.samlmu_censored(np.arange(8.0), threshold)


@pytest.mark.parametrize("threshold", [None, [0.5], object()])
def test_censored_moments_reject_a_threshold_that_is_not_a_number(threshold: object) -> None:
    with pytest.raises(ValueError, match="number"):
        lmoments.samlmu_censored(np.arange(8.0), threshold)  # type: ignore[arg-type]


@pytest.mark.parametrize(("dtype", "threshold"), [(np.float16, 1e5), (np.float16, -1e5), (np.float32, 1e39)])
def test_censored_moments_reject_a_threshold_that_rounds_to_an_infinity(
    dtype: type[np.floating], threshold: float
) -> None:
    # a coarse dtype makes a large finite threshold an infinity, which would censor everything
    with pytest.raises(ValueError, match="finite"):
        lmoments.samlmu_censored(np.arange(1.0, 6.0, dtype=dtype), threshold)


def test_censored_moments_read_the_sample_no_more_often_than_samlmu() -> None:
    class Counting:
        """A lazy source, which a double conversion materializes twice."""

        calls = 0

        def __array__(self, dtype: object = None) -> np.ndarray:
            Counting.calls += 1
            return np.arange(1.0, 9.0)

    lmoments.samlmu(Counting())
    uncensored = Counting.calls
    Counting.calls = 0

    assert lmoments.samlmu_censored(Counting(), 0.0).shape == (3,)
    assert Counting.calls <= uncensored


_MIXED_ESTIMATORS = {"pe3": lmoments.pelpe3, "gev": lmoments.pelgev, "glo": lmoments.pelglo}


def _zero_inflated_block() -> np.ndarray:
    """Columns with no zeros, some zeros, only zeros, too few positives, and no observations."""
    rng = np.random.default_rng(5)
    block = rng.gamma(2.0, 15.0, (40, 5))
    block[rng.choice(40, 12, replace=False), 1] = 0.0
    block[:3, 1] = np.nan
    block[:, 2] = 0.0
    block[3:, 3] = 0.0
    block[:, 4] = np.nan
    return block


@pytest.mark.parametrize("distribution", _MIXED_ESTIMATORS)
def test_zero_inflated_fit_separates_the_zero_mass(distribution: str) -> None:
    block = _zero_inflated_block()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p0, *parameters = lmoments.fit_zero_inflated(block, distribution)

    zeros = (block == 0.0).sum(axis=0)
    np.testing.assert_array_equal(p0[:4], zeros[:4] / np.array([40, 37, 40, 40]))
    assert np.isnan(p0[4])
    for column in (0, 1):
        positive = block[block[:, column] > 0.0, column]
        expected = _MIXED_ESTIMATORS[distribution](*lmoments.samlmu(positive))
        np.testing.assert_array_equal([parameter[column] for parameter in parameters], expected)
        np.testing.assert_array_equal(
            lmoments.fit_zero_inflated(block[:, column], distribution), [p0[column], *expected]
        )
    assert np.isnan(np.array(parameters)[:, 2:]).all()


def test_zero_inflated_pe3_agrees_with_the_spi_fit() -> None:
    rng = np.random.default_rng(6)
    monthly = rng.gamma(2.0, 15.0, (40, 12))
    monthly[rng.random(monthly.shape) < 0.3] = 0.0
    expected = compute.pearson_parameters(monthly, 1981, 1981, 2020, compute.Periodicity.monthly)

    # samlmu centers the sample and the SPI fit does not, so only rounding differs
    np.testing.assert_allclose(lmoments.fit_zero_inflated(monthly, "pe3"), expected, rtol=1e-9)


@pytest.mark.parametrize("distribution", _MIXED_ESTIMATORS)
def test_zero_inflated_fit_follows_a_large_location_shift(distribution: str) -> None:
    positive = np.random.default_rng(8).gamma(2.0, 15.0, 40)
    series = np.concatenate([np.zeros(10), positive])
    shifted = np.concatenate([np.zeros(10), positive + 1e9])
    p0, loc, scale, shape = lmoments.fit_zero_inflated(series, distribution)

    moved = lmoments.fit_zero_inflated(shifted, distribution)
    # adding 1e9 rounds each value to 1.2e-7, about 1e-8 of the sample spread
    np.testing.assert_allclose((moved[0], moved[2], moved[3]), (p0, scale, shape), rtol=1e-6)
    # a relative tolerance on a location near 1e9 would pass an error of 1000
    np.testing.assert_allclose(moved[1] - 1e9, loc, rtol=0.0, atol=1e-5)


@pytest.mark.parametrize(
    ("distribution", "parameters", "oracle"),
    [
        ("pe3", (20.0, 8.0, 1.2), lambda x: stats.pearson3.cdf(x, 1.2, loc=20.0, scale=8.0)),
        ("gev", (20.0, 8.0, -0.2), lambda x: stats.genextreme.cdf(x, -0.2, loc=20.0, scale=8.0)),
        ("gev", (20.0, 8.0, 1e-12), lambda x: stats.gumbel_r.cdf(x, loc=20.0, scale=8.0)),
        ("glo", (20.0, 8.0, -0.2), lambda x: _glo_cdf(x, 20.0, 8.0, -0.2)),
    ],
)
def test_zero_inflated_cdf_mixes_the_zero_mass(
    distribution: str, parameters: tuple[float, float, float], oracle: Callable[[np.ndarray], np.ndarray]
) -> None:
    x = np.array([-1.0, 0.0, 1e-3, 15.0, 60.0, np.inf, np.nan])
    # zero takes the mixture too, so any fitted mass below zero is part of H(0) (#1758)
    expected = np.array([0.0, *(0.3 + 0.7 * oracle(x[1:5])), 1.0, np.nan])

    # 1e-10 covers the first-order effect of the 1e-12 shape against its Gumbel limit
    np.testing.assert_allclose(lmoments.cdf_zero_inflated(x, 0.3, *parameters, distribution), expected, rtol=1e-10)


@pytest.mark.parametrize(
    ("distribution", "parameters"),
    [("pe3", (5.0, 10.0, 1.0)), ("gev", (20.0, 8.0, -0.2)), ("glo", (20.0, 8.0, -0.2))],
)
def test_zero_inflated_cdf_is_right_continuous_at_zero(
    distribution: str, parameters: tuple[float, float, float]
) -> None:
    """Where the support reaches below zero, H(0) is the limit from above, not p0 (#1758)."""
    # 5e-324 is lost against a location of order 10, so F takes the same value at all three
    at_zero, negative_zero, just_above = lmoments.cdf_zero_inflated(
        np.array([0.0, -0.0, 5e-324]), 0.3, *parameters, distribution
    )

    assert at_zero > 0.3
    assert at_zero == negative_zero == just_above


@pytest.mark.parametrize("distribution", _MIXED_ESTIMATORS)
@pytest.mark.parametrize(
    "unfit", [(np.nan, np.nan, np.nan), (1.0, np.inf, 0.0), (np.inf, 2.0, 0.0), (1.0, 2.0, np.inf)]
)
def test_zero_inflated_cdf_without_a_continuous_fit(distribution: str, unfit: tuple[float, float, float]) -> None:
    x = np.array([-1.0, 0.0, 2.0, np.nan])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        all_zero = lmoments.cdf_zero_inflated(x, 1.0, *unfit, distribution)
        partial = lmoments.cdf_zero_inflated(x, 0.9, *unfit, distribution)

    np.testing.assert_array_equal(all_zero, [0.0, 1.0, 1.0, np.nan])
    np.testing.assert_array_equal(partial, [0.0, 0.9, np.nan, np.nan])


@pytest.mark.parametrize("p0", [np.nan, -0.1, 1.1])
def test_zero_inflated_cdf_is_missing_without_a_usable_zero_mass(p0: float) -> None:
    result = lmoments.cdf_zero_inflated(np.array([-1.0, 0.0, 2.0]), p0, 1.0, 1.0, 0.0, "gev")
    assert np.isnan(result).all()


def test_zero_inflated_fit_and_cdf_broadcast_over_cells() -> None:
    block = _zero_inflated_block()
    probabilities = lmoments.cdf_zero_inflated(block, *lmoments.fit_zero_inflated(block, "gev"), "gev")

    assert probabilities.shape == block.shape
    p0, loc, scale, shape = (parameter[1] for parameter in lmoments.fit_zero_inflated(block, "gev"))
    at_zero = p0 + (1.0 - p0) * stats.genextreme.cdf(0.0, shape, loc=loc, scale=scale)
    # 1e-12 covers the rounding between the two GEV CDF implementations
    np.testing.assert_allclose(probabilities[block[:, 1] == 0.0, 1], at_zero, rtol=1e-12)
    assert ((probabilities[3:, :2] >= 0.0) & (probabilities[3:, :2] <= 1.0)).all()
    assert isinstance(lmoments.cdf_zero_inflated(2.0, 0.5, 1.0, 1.0, 0.0, "gev"), float)


def test_zero_inflated_cdf_treats_a_masked_quantile_as_missing() -> None:
    x = np.ma.array([0.0, 2.0, -9999.0], mask=[0, 0, 1])
    result = lmoments.cdf_zero_inflated(x, 0.3, 1.0, 1.0, 0.0, "gev")
    # the Gumbel F(0) with location 1 and scale 1 is exp(-e)
    np.testing.assert_allclose(result[0], 0.3 + 0.7 * np.exp(-np.e), rtol=1e-12)
    assert np.isnan(result[2])


@pytest.mark.parametrize("position", range(4))
def test_zero_inflated_cdf_treats_a_masked_parameter_as_missing(position: int) -> None:
    parameters: list[float | np.ma.MaskedArray] = [0.3, 1.0, 1.0, 0.0]
    parameters[position] = np.ma.array([parameters[position]] * 2, mask=[0, 1])
    result = lmoments.cdf_zero_inflated(np.array([2.0, 2.0]), *parameters, "gev")
    assert np.isfinite(result[0])
    assert np.isnan(result[1])


@pytest.mark.parametrize("negative", [-0.5, -np.inf])
def test_zero_inflated_fit_rejects_negative_values(negative: float) -> None:
    with pytest.raises(ValueError, match="negative"):
        lmoments.fit_zero_inflated(np.array([0.0, 1.0, 2.0, 3.0, negative]), "pe3")
    # a masked negative is missing, not an observation
    masked = np.ma.array([0.0, 1.0, 2.0, 3.0, 5.0, negative], mask=[0, 0, 0, 0, 0, 1])
    assert lmoments.fit_zero_inflated(masked, "pe3")[0] == 0.2


def test_zero_inflated_helpers_reject_an_unknown_distribution() -> None:
    with pytest.raises(ValueError, match="gamma"):
        lmoments.fit_zero_inflated(np.arange(8.0), "gamma")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="gamma"):
        lmoments.cdf_zero_inflated(1.0, 0.5, 1.0, 1.0, 0.0, "gamma")  # type: ignore[arg-type]
    # an unhashable value is not a distribution name either
    with pytest.raises(ValueError, match="pe3"):
        lmoments.fit_zero_inflated(np.arange(8.0), ["pe3"])  # type: ignore[arg-type]


def _pearson3_quantile(skew: float) -> Callable[..., np.ndarray]:
    """
    Quantiles of Pearson III with mean 10, standard deviation 3 and skewness ``skew``, at ``f``.

    The standardized variable is a gamma variate of shape ``4 / skew**2``, reflected for a negative
    skew, so it is inverted with the incomplete gamma inverses from the smaller of ``f`` and
    ``v = 1 - f``. ``stats.pearson3.isf`` is ``ppf(1 - v)``, which cannot resolve the upper tail.
    Below ``abs(skew)`` of 1e-6 the gamma shape passes 4e12, beyond those inverses; the first-order
    Cornish-Fisher quantile is then good to the order of ``skew**2``.
    """
    gamma_shape = 4.0 / skew**2 if abs(skew) >= 1e-6 else np.inf

    def quantile(f: np.ndarray, v: np.ndarray | None = None) -> np.ndarray:
        v = 1.0 - f if v is None else v
        upper = v < 0.5
        if skew > 0.0 and gamma_shape < np.inf:
            gamma = np.where(upper, special.gammainccinv(gamma_shape, v), special.gammaincinv(gamma_shape, f))
            standard = (gamma - gamma_shape) / np.sqrt(gamma_shape)
        elif skew < 0.0 and gamma_shape < np.inf:
            gamma = np.where(upper, special.gammaincinv(gamma_shape, v), special.gammainccinv(gamma_shape, f))
            standard = -(gamma - gamma_shape) / np.sqrt(gamma_shape)
        else:
            normal = np.where(upper, -special.ndtri(v), special.ndtri(f))
            standard = normal + skew * (normal**2 - 1.0) / 6.0
        return 10.0 + 3.0 * standard

    return quantile


def _censored_quantile(distribution: str, shape: float) -> Callable[..., np.ndarray]:
    """
    Quantiles of GEV(10, 3, shape), GLO(10, 3, shape) or PE3(10, 3, shape) at a probability ``f``.

    Given the survival probability ``v = 1 - f`` too, the upper half is read from it, which
    keeps the tail that ``f`` cannot resolve.
    """
    if distribution == "pe3":
        return _pearson3_quantile(skew=shape)

    def frozen(sign: float) -> stats.distributions.rv_frozen:
        if distribution == "gev":
            return stats.genextreme(c=shape, loc=10.0, scale=3.0)
        return _glo(loc=sign * 10.0, scale=3.0, shape=-abs(shape))

    # a GLO of positive shape is the reflection of one of negative shape
    reflected = distribution == "glo" and shape > 0.0
    parent = frozen(sign=-1.0 if reflected else 1.0)

    def quantile(f: np.ndarray, v: np.ndarray | None = None) -> np.ndarray:
        v = 1.0 - f if v is None else v
        if reflected:
            return -np.where(v < 0.5, parent.ppf(v), parent.isf(f))
        return np.where(v < 0.5, parent.isf(v), parent.ppf(f))

    return quantile


def _upper_integral(integrand: Callable[..., float], lower: float) -> float:
    """Integral over lower < f < 1 of ``integrand(f, v)``, taken in v = 1 - f over the upper half."""
    middle = (lower + 1.0) / 2.0
    pieces = (
        (lambda f: integrand(f=f, v=1.0 - f), lower, middle),
        (lambda v: integrand(f=1.0 - v, v=v), 0.0, 1.0 - middle),
    )
    return sum(integrate.quad(func=func, a=a, b=b, epsabs=0.0, epsrel=2e-14, limit=500)[0] for func, a, b in pieces)


def _partial_lmoments(b0: float, b1: float, b2: float) -> np.ndarray:
    """(l1, l2, t3) combined from partial PWMs, as ``samlmu_censored`` combines them."""
    l2 = 2.0 * b1 - b0
    return np.array([b0, l2, (6.0 * b2 - 6.0 * b1 + b0) / l2])


_CENSORED_ROUND_TRIPS = [
    *(("gev", shape) for shape in (-0.4, -0.15, 0.0, 1e-4, 0.15, 0.4, 1.5)),
    *(("glo", shape) for shape in (-0.4, -0.15, 0.0, 1e-4, 0.15, 0.4)),
    # the skew, not Hosking's k; abs(skew) below 0.01 is where the weights come from a cubic
    *(("pe3", skew) for skew in (-2.0, -0.5, -5e-3, 0.0, 1e-4, 5e-3, 0.5, 2.0, 4.0)),
]
# every distribution fit_censored takes, with the estimator it must equal when nothing is censored
_CENSORED_FITS = [("gev", lmoments.pelgev), ("glo", lmoments.pelglo), ("pe3", lmoments.pelpe3)]


@pytest.mark.parametrize("skew", [-8.0, -2.0, -0.5, 0.0, 1e-4, 0.5, 2.0, 9.5])
def test_the_pearson3_oracle_matches_scipy(skew: float) -> None:
    f = np.array([1e-3, 0.2, 0.5, 0.8, 0.999])

    np.testing.assert_allclose(
        _pearson3_quantile(skew=skew)(f=f), stats.pearson3.ppf(f, skew, loc=10.0, scale=3.0), rtol=1e-8
    )


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
# the tolerance grows as the censored share nears 1, where the shape ratio spans only 1 - F0
@pytest.mark.parametrize(
    ("censored_share", "tolerance"), [(0.0, 1e-8), (0.2, 1e-8), (0.5, 1e-8), (0.9, 1e-7), (0.99, 1e-4)]
)
@pytest.mark.parametrize(("distribution", "shape"), _CENSORED_ROUND_TRIPS)
def test_censored_fit_round_trip(distribution: str, shape: float, censored_share: float, tolerance: float) -> None:
    quantile = _censored_quantile(distribution=distribution, shape=shape)
    betas = [
        _upper_integral(integrand=lambda f, v, r=r: quantile(f=f, v=v) * f**r, lower=censored_share) for r in range(3)
    ]

    fitted = lmoments._fit_partial(
        moments=_partial_lmoments(*betas), censored_share=censored_share, distribution=distribution
    )

    np.testing.assert_allclose(fitted, (10.0, 3.0, shape), rtol=0, atol=tolerance)


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
@pytest.mark.parametrize("censored_share", [0.0, 0.3, 0.9])
@pytest.mark.parametrize("shape", [-1.5e-3, -1e-3, -5e-4, -1e-7, 0.0, 1e-7, 5e-4, 1e-3, 1.5e-3])
@pytest.mark.parametrize(
    ("distribution", "log_variate"),
    [("gev", lambda f, v: np.log(-np.log1p(-v))), ("glo", lambda f, v: np.log(v) - np.log(f))],
)
def test_censored_weights_are_accurate_near_zero_shape(
    distribution: str, log_variate: Callable[..., float], shape: float, censored_share: float
) -> None:
    # H_r, the integral of (1 - exp(k L)) / k * F**r, in a form that does not cancel at k = 0
    h0, h1, h2 = (
        _upper_integral(
            integrand=lambda f, v, r=r: -log_variate(f=f, v=v) * special.exprel(shape * log_variate(f=f, v=v)) * f**r,
            lower=censored_share,
        )
        for r in range(3)
    )
    a0, a1, a2 = ((1.0 - censored_share ** (r + 1)) / (r + 1) for r in range(3))

    weights = lmoments._censored_weights(shape=shape, censored_share=censored_share, distribution=distribution)

    # the cubic across abs(k) < 1e-3 and the closed forms around it are both good to 1e-8; the
    # GLO H0 of an uncensored sample crosses zero at k = 0, hence the absolute floor
    np.testing.assert_allclose(weights, (h1 * a0 - h0 * a1, h2 * a0 - h0 * a2, h0), rtol=1e-8, atol=1e-12)


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
@pytest.mark.parametrize("censored_share", [0.0, 0.3, 0.9, 0.99])
# across abs(skew) < 0.01, where the weights are read from a cubic, and the direct evaluation around it;
# and three isolated skews where tanhsinh with its default minimum level returned a wrong E_1 or E_2
# without warning: E_2 off by a factor of 90 at 0.204 without censoring, E_1 off by 2.5e-3 at 1.79528
# for a share of 0.9, and by 2.4e-3 at 1.715 for a share of 0.99
@pytest.mark.parametrize(
    "skew", [-0.03, -0.015, -0.01, -5e-3, -1e-7, 0.0, 1e-7, 5e-3, 0.0099, 0.01, 0.015, 0.03, 0.204, 1.715, 1.79528]
)
def test_censored_pe3_weights_match_quadrature_of_the_quantile(skew: float, censored_share: float) -> None:
    quantile = _pearson3_quantile(skew=skew)
    # H_r, the integral of the standardized quantile times F**r above the censored share
    h0, h1, h2 = (
        _upper_integral(
            integrand=lambda f, v, r=r: (quantile(f=f, v=v) - 10.0) / 3.0 * f**r,
            lower=censored_share,
        )
        for r in range(3)
    )
    a0, a1, a2 = ((1.0 - censored_share ** (r + 1)) / (r + 1) for r in range(3))

    weights = lmoments._censored_weights(shape=skew, censored_share=censored_share, distribution="pe3")

    # H0 of an uncensored sample is zero, hence the absolute floor
    np.testing.assert_allclose(weights, (h1 * a0 - h0 * a1, h2 * a0 - h0 * a2, h0), rtol=1e-8, atol=1e-12)


def _complete_pe3_l_moments(skew: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """lambda_2 and tau_3 of the standardized Pearson III: tau_3 = 6 I_{1/3}(a, 2a) - 3, reflected for a negative skew."""
    gamma_shape = 4.0 / skew**2
    l2 = special.poch(gamma_shape, 0.5) / np.sqrt(np.pi * gamma_shape)
    return l2, np.sign(skew) * (6.0 * special.betainc(gamma_shape, 2.0 * gamma_shape, 1.0 / 3.0) - 3.0)


@pytest.mark.parametrize("skew", [-5.0, -1.0, -0.05, 0.05, 1.0, 5.0])
def test_complete_censored_pe3_weights_are_the_hosking_wallis_l_moments(skew: float) -> None:
    l2, t3 = _complete_pe3_l_moments(np.array(skew))

    e1, e2, h0 = lmoments._censored_weights(shape=skew, censored_share=0.0, distribution="pe3")

    # E_1 = beta_1 = l2 / 2 and E_2 = beta_2 = (t3 + 3) l2 / 6 when the standardized mean is zero
    np.testing.assert_allclose([e1, e2], [l2 / 2.0, (t3 + 3.0) * l2 / 6.0], rtol=1e-9)
    assert abs(h0) < 1e-12


def test_complete_censored_pe3_weights_are_the_hosking_wallis_l_moments_at_every_skew() -> None:
    # the closed form is the oracle at every skew tried: a grid, and the isolated skews where tanhsinh
    # with its default minimum level converged falsely (found among 2,000,000 random skews)
    isolated = [0.204, 1.4875889, 1.7344107, 1.7620, 1.76203, 1.92083319, 0.5631549, 0.8176896, 1.1543436]
    magnitude = np.concatenate([np.linspace(0.011, 10.0, 8001), isolated])
    skew = np.concatenate([magnitude, -magnitude])
    l2, t3 = _complete_pe3_l_moments(skew)

    e1, e2, h0 = lmoments._censored_weights(shape=skew, censored_share=np.zeros_like(skew), distribution="pe3")

    # a relative tolerance of 1e-8 bounds the quadrature, which the grid shows to be good to 1e-10
    np.testing.assert_allclose(e1, l2 / 2.0, rtol=1e-8, atol=0.0)
    np.testing.assert_allclose(e2, (t3 + 3.0) * l2 / 6.0, rtol=1e-8, atol=0.0)
    assert np.abs(h0).max() < 1e-12


def test_pe3_quadrature_converges_where_scipy_1_15_needs_more_than_ten_levels() -> None:
    # limits an ulp off those of skew 4.975533, as x86 CI computed them: scipy 1.15 stops this E_1
    # integral at its default maximum level of 10 and converges at level 12
    skew = 4.975533
    gamma_shape = 4.0 / skew**2
    l2, t3 = _complete_pe3_l_moments(np.array(skew))

    result = integrate.tanhsinh(
        lmoments._pe3_integrand,
        0.0,
        float.fromhex("0x1.133c8a23a483ap+5"),
        args=(np.array([0.0, 1.0]), np.array(gamma_shape), np.array(True), np.ones(()), np.zeros(())),
        minlevel=lmoments._PE3_QUADRATURE_MINLEVEL,
        maxlevel=lmoments._PE3_QUADRATURE_MAXLEVEL,
    )

    assert result.success.all()
    weights = result.integral / (np.array([2.0, 3.0]) * np.sqrt(gamma_shape))
    np.testing.assert_allclose(weights, [l2 / 2.0, (t3 + 3.0) * l2 / 6.0], rtol=1e-8)


@pytest.mark.parametrize("skew", [-9.5, -8.0, -5.0, 5.0, 8.0, 9.5, 9.99])
def test_censored_pe3_fit_recovers_skews_near_its_bracket_without_censoring(skew: float) -> None:
    # complete-sample moments of PE3(10, 3, skew) in closed form
    l2, t3 = _complete_pe3_l_moments(np.array(skew))

    fitted = lmoments._fit_partial(moments=np.array([10.0, 3.0 * l2, t3]), censored_share=0.0, distribution="pe3")

    np.testing.assert_allclose(fitted, (10.0, 3.0, skew), rtol=0.0, atol=1e-9)


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
@pytest.mark.parametrize(
    ("skew", "censored_share"), [(-8.0, 0.2), (-5.0, 0.2), (-5.0, 0.5), (5.0, 0.5), (8.0, 0.9), (9.5, 0.9)]
)
def test_censored_pe3_fit_recovers_skews_near_its_bracket_with_censoring(skew: float, censored_share: float) -> None:
    quantile = _pearson3_quantile(skew=skew)
    betas = [
        _upper_integral(integrand=lambda f, v, r=r: quantile(f=f, v=v) * f**r, lower=censored_share) for r in range(3)
    ]

    fitted = lmoments._fit_partial(moments=_partial_lmoments(*betas), censored_share=censored_share, distribution="pe3")

    # a skew of -5 at a share of 0.5 is the least accurate, at 4e-10
    np.testing.assert_allclose(fitted, (10.0, 3.0, skew), rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("skew", [-11.0, 11.0])
def test_censored_pe3_fit_is_nan_beyond_its_skew_bracket(skew: float) -> None:
    l2, t3 = _complete_pe3_l_moments(np.array(skew))

    fitted = lmoments._fit_partial(moments=np.array([10.0, 3.0 * l2, t3]), censored_share=0.0, distribution="pe3")

    assert np.isnan(fitted).all()


@pytest.mark.parametrize("distribution", ["gev", "glo"])
def test_censored_shape_ratio_decreases_across_its_bracket(distribution: str) -> None:
    lower, upper = lmoments._CENSORED[distribution].bracket
    shape = np.linspace(lower, upper, 2001)
    for censored_share in (0.0, 0.05, 0.3, 0.6, 0.9, 0.99, 0.999):
        e1, e2, _ = lmoments._censored_weights(shape=shape, censored_share=censored_share, distribution=distribution)
        assert (np.diff(e2 / e1) < 0.0).all(), censored_share


def test_censored_pe3_skew_ratio_increases_across_its_bracket() -> None:
    lower, upper = lmoments._CENSORED["pe3"].bracket
    skew = np.linspace(lower, upper, 2001)
    for censored_share in (0.0, 0.05, 0.3, 0.6, 0.9, 0.99, 0.999):
        e1, e2, _ = lmoments._censored_weights(shape=skew, censored_share=censored_share, distribution="pe3")
        assert (e1 > 0.0).all(), censored_share
        assert (np.diff(e2 / e1) > 0.0).all(), censored_share


@pytest.mark.parametrize(("distribution", "estimator"), _CENSORED_FITS)
@pytest.mark.parametrize("threshold", [-50.0, -1e3])
def test_censored_fit_with_nothing_censored_matches_the_complete_fit(
    distribution: str, estimator: Callable[..., tuple], threshold: float
) -> None:
    block = stats.genextreme.rvs(c=0.1, loc=10.0, scale=3.0, size=(200, 3), random_state=106)

    fitted = lmoments.fit_censored(values=block, threshold=threshold, distribution=distribution)

    np.testing.assert_allclose(fitted, estimator(*lmoments.samlmu(values=block)), rtol=0, atol=1e-9)


def test_censored_pe3_without_censoring_uses_the_complete_normal_limit() -> None:
    sample = np.array([-2.0, -1.0, 0.0, 1.0, 2.0 + 4e-8])
    expected = lmoments.pelpe3(*lmoments.samlmu(sample))
    assert expected[2] == 0.0

    fitted = lmoments.fit_censored(values=sample, threshold=-3.0, distribution="pe3")

    np.testing.assert_array_equal(fitted, expected)


@pytest.mark.parametrize(("distribution", "estimator"), _CENSORED_FITS)
@pytest.mark.parametrize(
    ("sample", "threshold"),
    [
        (1e15 + np.array([0.0, 1.0, 2.0, 8.0, 13.0]), 0.0),  # far above the threshold
        (np.array([1.0, 2.0, 3.0, 5.0, 8.0, 13.0]), -1e15),
        (np.array([-13.0, -8.0, -5.0, -3.0, -2.0, -1.0]), -1e20),  # subtraction would erase the spread
        (1e308 + 1e300 * np.arange(5.0) ** 2, -1e308),  # subtraction would overflow
    ],
)
def test_censored_fit_keeps_the_spread_far_from_the_threshold(
    distribution: Literal["gev", "glo", "pe3"], estimator: Callable[..., tuple], sample: np.ndarray, threshold: float
) -> None:
    loc, scale, shape = estimator(*lmoments.samlmu(values=sample))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted = lmoments.fit_censored(values=sample, threshold=threshold, distribution=distribution)

    # An absolute tolerance keeps the large location from hiding a loss of precision.
    tolerance = max(1e-9 * scale, 4.0 * np.spacing(abs(loc)))
    np.testing.assert_allclose(fitted[0], loc, rtol=0.0, atol=tolerance)
    np.testing.assert_allclose(fitted[1:], (scale, shape), rtol=1e-9)


def test_censored_fit_is_nan_when_the_complete_gev_shape_is_outside_the_bracket() -> None:
    sample = np.array([1.0, 2.0, 2.0, 2.0001])
    assert lmoments.pelgev(*lmoments.samlmu(values=sample))[2] > 10.0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted = lmoments.fit_censored(values=sample, threshold=0.0, distribution="gev")

    assert np.isnan(fitted).all()


def test_censored_fit_is_nan_when_the_complete_pe3_skew_is_outside_the_bracket() -> None:
    sample = np.array([1.0, 2.0, 2.0, 2.0001])
    assert lmoments.pelpe3(*lmoments.samlmu(values=sample))[2] < -10.0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted = lmoments.fit_censored(values=sample, threshold=0.0, distribution="pe3")

    assert np.isnan(fitted).all()


@pytest.mark.parametrize("row", [0, 1], ids=["E_1", "E_2"])
def test_censored_pe3_weights_are_nan_where_the_quadrature_does_not_converge(
    monkeypatch: pytest.MonkeyPatch, row: int
) -> None:
    skew = np.array([-2.0, 0.5, 2.0])
    share = np.array([0.3, 0.3, 0.3])
    expected = lmoments._pe3_direct_weights(shape=skew, censored_share=share)
    assert np.isfinite(expected).all()
    real = lmoments.integrate.tanhsinh

    def fail_the_middle_column(*args: object, **kwargs: object) -> object:
        result = real(*args, **kwargs)
        result.success[row, 1] = False
        return result

    monkeypatch.setattr(lmoments.integrate, "tanhsinh", fail_the_middle_column)

    weights = lmoments._pe3_direct_weights(shape=skew, censored_share=share)

    assert np.isnan(weights[:, 1]).all()
    np.testing.assert_array_equal(weights[:, [0, 2]], expected[:, [0, 2]])


def test_censored_fit_screens_a_location_that_overflows_after_restoring_the_threshold() -> None:
    excess = 1e303 * np.array([0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    threshold = -np.finfo(float).max
    relative_fit = lmoments.fit_censored(values=excess, threshold=0.0, distribution="gev")
    assert np.isfinite(relative_fit).all()
    assert relative_fit[0] < 0.0

    with np.errstate(over="raise"):
        fitted = lmoments.fit_censored(values=threshold + excess, threshold=threshold, distribution="gev")

    assert np.isnan(fitted).all()


@pytest.mark.parametrize("distribution", ["gev", "glo", "pe3"])
@pytest.mark.parametrize(("length", "fitted"), [(4000, True), (4005, False)])
def test_censored_fit_refuses_a_censored_share_above_its_limit(distribution: str, length: int, fitted: bool) -> None:
    # four values above the threshold: a censored share of 0.999 in 4000, and just over it in 4005
    sample = np.zeros(length)
    sample[:4] = [1.0, 2.0, 3.5, 6.0]

    result = lmoments.fit_censored(values=sample, threshold=0.0, distribution=distribution)

    assert (np.isfinite(result) if fitted else np.isnan(result)).all()


@pytest.mark.parametrize(
    ("distribution", "shape"),
    [("gev", -0.2), ("gev", 0.2), ("glo", -0.2), ("glo", 0.2), ("pe3", -1.0), ("pe3", 1.0)],
)
def test_censored_fit_recovers_the_parent(distribution: str, shape: float) -> None:
    quantile = _censored_quantile(distribution=distribution, shape=shape)
    sample = quantile(f=np.random.default_rng(107).uniform(size=400_000))

    fitted = lmoments.fit_censored(values=sample, threshold=float(quantile(f=0.3)), distribution=distribution)

    np.testing.assert_allclose(fitted, (10.0, 3.0, shape), rtol=0.03)


@pytest.mark.parametrize("distribution", ["gev", "glo", "pe3"])
def test_censored_fit_follows_a_change_of_location_and_scale(distribution: str) -> None:
    # a small sample far from zero: only moments of the excess over the threshold are invariant
    sample = stats.genextreme.rvs(c=0.1, loc=10.0, scale=3.0, size=40, random_state=108)
    loc, scale, shape = lmoments.fit_censored(values=sample, threshold=9.0, distribution=distribution)

    moved = lmoments.fit_censored(values=5.0 * sample + 1000.0, threshold=1045.0, distribution=distribution)

    np.testing.assert_allclose(moved, (5.0 * loc + 1000.0, 5.0 * scale, shape), rtol=1e-9)


@pytest.mark.parametrize("distribution", ["gev", "glo", "pe3"])
def test_censored_fit_screens_unusable_columns(distribution: str) -> None:
    nan = np.nan
    block = np.column_stack(
        [
            np.arange(12.0),  # every value censored
            [*np.zeros(9), 21.0, 22.0, 24.0],  # three values above the threshold
            np.full(12, nan),
            [*np.arange(11.0) + 15.0, np.inf],
            [*np.arange(11.0) + 15.0, -np.inf],
            [*np.zeros(8), *np.full(4, 990.1)],  # no spread above the threshold
            [*np.zeros(8), 21.0, 22.0, 24.0, 29.0],  # usable
            # so far into the heavy tail that the shape would be -1
            [*np.zeros(8), 21.0, 21.0 + 1e-9, 21.0 + 2e-9, 1e15],
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted = np.stack(lmoments.fit_censored(values=block, threshold=20.0, distribution=distribution))
        empty = np.stack(lmoments.fit_censored(values=np.empty((0, 2)), threshold=20.0, distribution=distribution))

    usable = np.arange(block.shape[1]) == 6
    assert np.isfinite(fitted[:, usable]).all()
    assert np.isnan(fitted[:, ~usable]).all()
    assert np.isnan(empty).all()


@pytest.mark.parametrize("distribution", ["gev", "glo", "pe3"])
def test_censored_fit_works_column_by_column_on_any_shape(distribution: Literal["gev", "glo", "pe3"]) -> None:
    block = _ragged_block()
    block[:, 0] += 50.0  # This column has no censored observations.

    def fit(values: np.ndarray) -> np.ndarray:
        return np.stack(lmoments.fit_censored(values=values, threshold=5.0, distribution=distribution))

    expected = np.stack([fit(values=block[:, i]) for i in range(block.shape[1])], axis=1)
    masked = np.ma.array(np.where(np.isnan(block), 700.0, block), mask=np.isnan(block))

    assert np.isfinite(expected).any()
    np.testing.assert_array_equal(fit(values=block), expected)
    np.testing.assert_array_equal(fit(values=masked), expected)
    np.testing.assert_array_equal(fit(values=block.reshape(40, 2, 3)), expected.reshape(3, 2, 3))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("distribution", ["gev", "glo", "pe3"])
def test_censored_fit_matches_exact_partial_moments(distribution: str, dtype: type[np.floating]) -> None:
    # a missing value, four values tied at the threshold of 2 and six above it: F0 = 4 / 10
    values = np.array([np.nan, 2.0, 2.0, 2.0, 2.0, 3.0, 4.0, 5.5, 7.0, 10.0, 15.0], dtype=dtype)
    excess = [0.0] * 4 + [1.0, 2.0, 3.5, 5.0, 8.0, 13.0]
    betas = [float(_partial_pwm(sample=excess, threshold=0.0, order=order)) for order in range(3)]
    loc, scale, shape = lmoments._fit_partial(
        moments=_partial_lmoments(*betas), censored_share=0.4, distribution=distribution
    )

    fitted = lmoments.fit_censored(values=values, threshold=2.0, distribution=distribution)

    assert np.isfinite(fitted).all()
    np.testing.assert_allclose(fitted, (loc + 2.0, scale, shape), rtol=1e-12)


def test_censored_fit_returns_scalars_for_a_series() -> None:
    sample = np.array([0.0, 0.0, 1.0, 2.0, 3.5, 5.0, 8.0, 13.0])
    fitted = lmoments.fit_censored(values=sample, threshold=0.0, distribution="gev")
    assert all(isinstance(value, float) for value in fitted)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_censored_fit_censors_ties_at_a_decimal_threshold(dtype: type[np.floating]) -> None:
    # float32(0.1) exceeds the float64 0.1, yet it is a value recorded at the threshold
    values = np.array([0.1, 0.1, 0.1, 1.0, 2.0, 3.0, 5.0, 9.0], dtype=dtype)
    zeroed = np.array([0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 5.0, 9.0], dtype=dtype)
    threshold = float(dtype(0.1))

    fitted = lmoments.fit_censored(values=values, threshold=0.1, distribution="gev")
    reference = lmoments.fit_censored(values=np.maximum(zeroed, dtype(0.1)), threshold=threshold, distribution="gev")

    assert np.isfinite(fitted).all()
    np.testing.assert_array_equal(fitted, reference)


@pytest.mark.parametrize("threshold", [np.nan, np.inf, None, 10**400, np.array([0.0]), np.complex128(1j), np.ma.masked])
def test_censored_fit_rejects_an_unusable_threshold(threshold: object) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="threshold"):
            lmoments.fit_censored(values=np.arange(8.0), threshold=threshold, distribution="gev")  # type: ignore[arg-type]


@pytest.mark.parametrize("distribution", ["gamma", ["gev"]])
def test_censored_fit_rejects_an_unknown_distribution(distribution: object) -> None:
    with pytest.raises(ValueError, match="gev, glo, pe3"):
        lmoments.fit_censored(values=np.arange(8.0), threshold=1.0, distribution=distribution)  # type: ignore[arg-type]
