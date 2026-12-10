"""Parity of the Rust beta kernels with Python (#1432).

The companion of ``test_native_parity_distributions.py`` for the beta distribution: the method-of-moments fit,
the CDF, the transform that mixes the boundary masses, and the two surfaces that reach them
(``energy.srepi`` and ``energy.standardized_demand_index``). Each case runs once through the Rust kernels, proved
by the recorder, and once through the pure-Python reference, at ``rtol = atol = 1e-10`` with matching NaN
positions. The kernel evaluates the crate's Cephes ``incbet`` where SciPy evaluates Boost's ``ibeta``, so the CDF
cases also compare the normal score after the index's +-3.09 clip, which magnifies a probability error in the
tails, and one case sits where Cephes's 300-term continued fraction missed that contract by 4.5e-9.

Skipped when the extension is not built, unless ``CLIMATE_INDICES_REQUIRE_NATIVE=1`` is set, as in CI's native legs.
"""

from __future__ import annotations

import functools
import operator
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import scipy.special
import xarray as xr

from climate_indices import compute, energy
from climate_indices._distributions import beta as beta_family
from climate_indices.drought import indices
from tests import conftest
from tests.test_native_parity import ATOL, RTOL, _assert_parity, _Recorder, _rust_and_python

native = conftest.import_native()

_BETA = {"beta_parameters", "beta_cdf"}
_MONTHLY = compute.Periodicity.monthly
_CLIP = 3.09


def _bits(values: np.ndarray) -> np.ndarray:
    """Exact float64 bit patterns, so two NaN payloads still compare equal."""
    return np.ascontiguousarray(values, dtype=np.float64).view(np.uint64)


def _assert_close(rust: np.ndarray, python: np.ndarray) -> None:
    np.testing.assert_allclose(rust, python, rtol=RTOL, atol=ATOL, equal_nan=True)


def _clipped_scores(probabilities: np.ndarray) -> np.ndarray:
    """What ``standardized_index`` reports for a probability: its normal score, clipped to +-3.09."""
    with np.errstate(all="ignore"):
        return np.clip(scipy.special.ndtri(probabilities), -_CLIP, _CLIP)


def _bounded(years: int = 40, seed: int = 1432, cells: tuple[int, ...] = ()) -> np.ndarray:
    """A (years, 12, ``*cells``) bounded series: a beta sample with exact 0s, exact 1s and gaps."""
    rng = np.random.default_rng(seed)
    values = rng.beta(2.0, 5.0, size=(years, 12, *cells))
    values[rng.random(values.shape) < 0.08] = 0.0
    values[rng.random(values.shape) < 0.05] = 1.0
    values[rng.random(values.shape) < 0.04] = np.nan
    return values


def _edge_columns() -> np.ndarray:
    """One calibration column per fit edge case, 30 years long."""
    rng = np.random.default_rng(14320)
    rows = 30
    nearest_one = np.nextafter(1.0, 0.0)
    columns = {
        "interior": rng.beta(2.0, 3.0, rows),
        "all_zero": np.zeros(rows),
        "all_one": np.ones(rows),
        "all_missing": np.full(rows, np.nan),
        "one_interior": np.r_[0.4, np.zeros(rows // 2), np.ones(rows - rows // 2 - 1)],
        "constant": np.full(rows, 0.4),
        "wider_than_a_beta": np.where(np.arange(rows) % 2 == 0, 0.001, 0.999),
        # a value one ulp inside 1 and one at the smallest normal are interior observations, not masses
        "inside_the_boundaries": np.r_[
            np.full(rows // 2, nearest_one), np.linspace(np.finfo(float).tiny, 0.5, rows - rows // 2)
        ],
        "masses_and_gaps": np.where(
            rng.random(rows) < 0.3, np.nan, np.where(rng.random(rows) < 0.5, rng.beta(1, 1, rows), 0.0)
        ),
        "both_masses": np.where(rng.random(rows) < 0.5, rng.integers(0, 2, rows).astype(float), rng.beta(5, 2, rows)),
        # the support check tolerates 1e-12 outside [0, 1], so a rounding-band value is an input: it counts in the
        # denominator and is neither a mass nor an interior value, and -0.0 is an exact 0
        "rounding_band": np.r_[rng.beta(2.0, 3.0, rows - 10), np.full(5, -5e-13), np.full(5, 1.0 + 5e-13)],
        "negative_zero": np.r_[rng.beta(2.0, 3.0, rows - 6), np.full(6, -0.0)],
    }
    return np.stack(list(columns.values()), axis=1)


def _quantile_points(alphas: np.ndarray, betas: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """The values whose beta probability is the normal CDF of each score, one column per shape pair."""
    return np.stack(
        [scipy.special.betaincinv(a, b, scipy.special.ndtr(scores)) for a, b in zip(alphas, betas, strict=True)], axis=1
    )


# --- the fit -----------------------------------------------------------------------------


def test_the_fit_is_bit_identical_across_every_edge_column(monkeypatch):
    calibration = _edge_columns()
    rust, python, calls = _rust_and_python(monkeypatch, lambda: beta_family.fit_parameters(calibration))
    assert calls == {"beta_parameters"}
    for native_array, python_array in zip(rust, python, strict=True):
        assert native_array.dtype == python_array.dtype == np.float64
        np.testing.assert_array_equal(_bits(native_array), _bits(python_array))
    alphas, betas, probabilities_of_zero, probabilities_of_one = rust
    # an all-0 and an all-1 column keep their mass and have no shapes; a column without values has neither
    no_fit = [1, 2, 3, 4, 6]
    assert np.isnan(alphas[no_fit]).all()
    assert np.isnan(betas[no_fit]).all()
    assert (probabilities_of_zero[1], probabilities_of_one[2]) == (1.0, 1.0)
    assert np.isnan(probabilities_of_zero[3])
    assert np.isnan(probabilities_of_one[3])
    assert np.isfinite(alphas[[0, 7, 9]]).all()
    # a constant column has a variance of rounding noise, so both paths report an absurd finite shape
    assert alphas[5] > 1e20
    # rounding-band values are in the denominator but in neither mass; -0.0 is a zero
    assert (probabilities_of_zero[10], probabilities_of_one[10]) == (0.0, 0.0)
    assert np.isfinite(alphas[[10, 11]]).all()
    assert (probabilities_of_zero[11], probabilities_of_one[11]) == (6 / 30, 0.0)


@pytest.mark.parametrize("years", [2, 5, 8, 40, 127, 129, 300, 1000])
def test_a_single_column_sums_pairwise_as_numpy_does(monkeypatch, years):
    """One column reduces pairwise in NumPy and a wider block row by row, in the length classes the grouping splits on."""
    column = np.random.default_rng(years).beta(1.5, 4.0, size=(years, 1))
    column[::7] = 0.0
    if years >= 127:
        # the data must tell the orders apart, or this test would pass for either
        mask = (column > 0.0) & (column < 1.0)
        interior = np.where(mask, column, 0.0)[:, 0]
        mean = interior.sum() / np.count_nonzero(mask)
        squares = (np.where(mask, column, mean) - mean)[:, 0] ** 2
        for terms in (interior, squares):
            assert functools.reduce(operator.add, terms.tolist(), 0.0) != terms.sum()
    rust, python, calls = _rust_and_python(monkeypatch, lambda: beta_family.fit_parameters(column))
    assert calls == {"beta_parameters"}
    for native_array, python_array in zip(rust, python, strict=True):
        np.testing.assert_array_equal(_bits(native_array), _bits(python_array))


@pytest.mark.parametrize("layout", ["fortran", "transposed"])
def test_a_block_that_is_not_c_ordered_keeps_the_numpy_fit(monkeypatch, layout):
    """NumPy reduces such a block column by column where the kernel goes row by row, so the kernel is not dispatched."""
    block = _bounded(years=35, cells=(3,))
    calibration = (
        np.asfortranarray(block)
        if layout == "fortran"
        else np.transpose(np.ascontiguousarray(block.transpose(1, 2, 0)), (2, 0, 1))
    )
    assert not calibration.flags.c_contiguous
    rust, python, calls = _rust_and_python(monkeypatch, lambda: beta_family.fit_parameters(calibration))
    assert not calls
    for native_array, python_array in zip(rust, python, strict=True):
        np.testing.assert_array_equal(_bits(native_array), _bits(python_array))


@pytest.mark.parametrize(("rows", "value", "nan_shapes"), [(10, 0.1, True), (30, 0.3, False)])
def test_a_constant_step_in_a_fortran_block_keeps_the_numpy_fit_validity(monkeypatch, rows, value, nan_shapes):
    """A constant step has a variance of rounding noise, so the order of its sum decides whether it has a fit at all.

    NumPy sums a Fortran-ordered column pairwise: 10 x 0.1 then has a variance of 0 and no shapes, and 30 x 0.3 has a
    positive one and absurd finite shapes. The kernel sums row by row and gives the opposite in both cases (#1861).
    """
    calibration = np.full((rows, 12), value, order="F")
    rust, python, calls = _rust_and_python(monkeypatch, lambda: beta_family.fit_parameters(calibration))
    assert not calls
    assert np.isnan(rust[0]).all() == nan_shapes
    for native_array, python_array in zip(rust, python, strict=True):
        np.testing.assert_array_equal(_bits(native_array), _bits(python_array))


@pytest.mark.parametrize("cells", [(), (3,), (2, 2)])
def test_the_fit_keeps_the_cell_axes(monkeypatch, cells):
    calibration = _bounded(years=35, cells=cells)
    rust, python, calls = _rust_and_python(monkeypatch, lambda: beta_family.fit_parameters(calibration))
    assert calls == {"beta_parameters"}
    for native_array, python_array in zip(rust, python, strict=True):
        assert native_array.shape == (12, *cells)
        np.testing.assert_array_equal(_bits(native_array), _bits(python_array))


# --- the CDF -----------------------------------------------------------------------------


def test_the_cdf_matches_scipy_after_the_clip_where_x_ranges_beyond_the_support(monkeypatch):
    rng = np.random.default_rng(143)
    # shapes up to the dispatch limit, asymmetric so that swapping them changes the answer
    alphas = np.exp(rng.uniform(np.log(0.05), np.log(900.0), 24))
    betas = np.exp(rng.uniform(np.log(0.05), np.log(900.0), 24))
    alphas[5], betas[5] = np.nan, 2.0
    alphas[6], betas[6] = 2.0, np.nan
    values = np.concatenate(
        [
            _quantile_points(alphas, betas, np.linspace(-6.0, 6.0, 60)),
            # beyond the support, on the boundaries, missing and infinite: clipped onto [0, 1] first
            np.tile([[-0.5], [0.0], [1.0], [1.5], [np.nan], [np.inf], [-np.inf]], (1, 24)),
        ]
    )
    parameters = {"alpha": alphas, "beta": betas}
    rust, python, calls = _rust_and_python(monkeypatch, lambda: beta_family.cdf(values, parameters))
    assert calls == {"beta_cdf"}
    assert rust.shape == values.shape
    _assert_close(rust, python)
    _assert_close(_clipped_scores(rust), _clipped_scores(python))
    assert np.isnan(rust[:, 5]).all()
    assert np.isnan(rust[:, 6]).all()
    np.testing.assert_array_equal(rust[-7:-4, :5], np.tile([[0.0], [0.0], [1.0]], (1, 5)))


@pytest.mark.parametrize(
    ("alpha", "beta"), [(397.2, 0.05), (500.0, 0.05), (500.0, 0.0555), (350.0, 0.06), (300.0, 0.07)]
)
def test_the_cdf_converges_where_the_cephes_term_limit_missed_the_contract(alpha, beta):
    """Large a, small b, x near 1: a 300-term continued fraction is off by up to 9e-10 here, 4.5e-9 after ndtri."""
    probabilities = np.linspace(0.09, 0.14, 120)
    x = scipy.special.betaincinv(alpha, beta, probabilities)[:, np.newaxis]
    shapes = (np.array([alpha]), np.array([beta]))
    rust = native.beta_cdf(x, *shapes)
    python = scipy.special.betainc(alpha, beta, x)
    _assert_close(rust, python)
    _assert_close(_clipped_scores(rust), _clipped_scores(python))


def test_the_extreme_pair_of_issue_1432():
    """a = 397.2, b = 0.05, x = 0.99987: Boost's 0.1164498716181954 against 0.1164498713579 from 300 terms."""
    rust = native.beta_cdf(np.array([[0.99987]]), np.array([397.2]), np.array([0.05]))
    assert abs(rust[0, 0] - 0.11644987161819539894) < 1e-13


@pytest.mark.parametrize("shape", [beta_family.NATIVE_SHAPE_FLOOR, 1.0, 999.0, beta_family.NATIVE_SHAPE_LIMIT])
def test_shapes_in_the_range_run_native_and_agree_after_the_clip(monkeypatch, shape):
    alphas, betas = np.array([shape, 0.5]), np.array([2.0, shape])
    values = _quantile_points(alphas, betas, np.linspace(-5.0, 5.0, 40))
    rust, python, calls = _rust_and_python(
        monkeypatch, lambda: beta_family.cdf(values, {"alpha": alphas, "beta": betas})
    )
    assert calls == {"beta_cdf"}
    _assert_close(rust, python)
    _assert_close(_clipped_scores(rust), _clipped_scores(python))


@pytest.mark.parametrize(
    "pair",
    [(1000.0, 0.05), (0.05, 1000.0), (1000.0, 1000.0), (0.05, 0.05), (1000.0, 0.06)],
    ids=lambda pair: f"a{pair[0]:g}_b{pair[1]:g}",
)
def test_the_corners_of_the_shape_range_run_native_and_agree_after_the_clip(monkeypatch, pair):
    """The first shape against a very small second one needs 723 continued-fraction terms at (1000, 0.05), the most in range."""
    alphas, betas = np.array([pair[0]]), np.array([pair[1]])
    # the quantiles of a shape pair this skewed round to exactly 1 above a score near 1, which never reaches the
    # continued fraction, so the points just below 1 are listed as well
    just_below_one = (1.0 - np.logspace(-15.0, -1.0, 120))[:, np.newaxis]
    values = np.concatenate([_quantile_points(alphas, betas, np.linspace(-6.0, 6.0, 120)), just_below_one])
    assert ((values > 0.0) & (values < 1.0)).mean() > 0.6
    rust, python, calls = _rust_and_python(
        monkeypatch, lambda: beta_family.cdf(values, {"alpha": alphas, "beta": betas})
    )
    assert calls == {"beta_cdf"}
    _assert_close(rust, python)
    _assert_close(_clipped_scores(rust), _clipped_scores(python))


@pytest.mark.parametrize("outside", ["alpha", "beta"])
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(np.nextafter(beta_family.NATIVE_SHAPE_LIMIT, np.inf), id="above_the_limit"),
        pytest.param(np.nextafter(beta_family.NATIVE_SHAPE_FLOOR, 0.0), id="below_the_floor"),
        pytest.param(1e-3, id="far_below_the_floor"),
        pytest.param(0.0, id="zero"),
        pytest.param(-1.0, id="negative"),
        pytest.param(np.inf, id="infinite"),
    ],
)
def test_a_shape_outside_the_range_keeps_scipy(monkeypatch, outside, shape):
    """Above 1000 the kernel's arithmetic error grows (2e-8 at 1e6); below 0.05 the probe grids stop (9.4e-8 off at 1e-4)."""
    parameters = {"alpha": np.array([2.0, 3.0]), "beta": np.array([2.0, 3.0])}
    parameters[outside] = np.array([2.0, shape])
    values = np.full((6, 2), 0.4)
    rust, python, calls = _rust_and_python(monkeypatch, lambda: beta_family.cdf(values, parameters))
    assert not calls
    np.testing.assert_array_equal(rust, python)


def test_a_missing_shape_does_not_decline_the_block(monkeypatch):
    parameters = {"alpha": np.array([2.0, np.nan]), "beta": np.array([3.0, 3.0])}
    rust, _, calls = _rust_and_python(monkeypatch, lambda: beta_family.cdf(np.full((6, 2), 0.4), parameters))
    assert calls == {"beta_cdf"}
    assert np.isnan(rust[:, 1]).all()
    assert np.isfinite(rust[:, 0]).all()


def test_a_series_is_one_column_and_a_parameter_with_its_own_year_axis_keeps_scipy(monkeypatch):
    series = np.linspace(-0.1, 1.1, 25)
    rust, python, calls = _rust_and_python(monkeypatch, lambda: beta_family.cdf(series, {"alpha": 2.0, "beta": 3.0}))
    assert calls == {"beta_cdf"}
    assert rust.shape == series.shape
    _assert_close(rust, python)

    varying = {"alpha": np.full((3, 25), 2.0), "beta": np.full((3, 25), 3.0)}
    rust, python, calls = _rust_and_python(monkeypatch, lambda: beta_family.cdf(series, varying))
    assert not calls
    np.testing.assert_array_equal(rust, python)


@pytest.mark.parametrize(
    "operands",
    [
        pytest.param(lambda v, p: (v.astype(np.float32), p), id="float32_values"),
        pytest.param(lambda v, p: (np.ma.masked_invalid(v), p), id="masked_values"),
        pytest.param(lambda v, p: (v, {"alpha": np.ma.array(p["alpha"]), "beta": p["beta"]}), id="masked_alpha"),
        pytest.param(lambda v, p: (v, {"alpha": p["alpha"], "beta": p["beta"].astype(np.float32)}), id="float32_beta"),
        pytest.param(lambda v, p: (v, {"alpha": np.full((7, 3), 2.0), "beta": p["beta"]}), id="year_varying_alpha"),
        pytest.param(lambda v, p: (v, {"alpha": np.array([2.0, np.inf, 2.0]), "beta": p["beta"]}), id="infinite_alpha"),
        pytest.param(lambda v, p: (v, {"alpha": p["alpha"], "beta": np.array([3.0, np.inf, 2.0])}), id="infinite_beta"),
        pytest.param(lambda v, p: (xr.DataArray(v), p), id="labelled_values"),
    ],
)
def test_an_operand_that_is_not_plain_float64_keeps_the_scipy_cdf(monkeypatch, operands):
    values = np.random.default_rng(3).uniform(-0.2, 1.2, size=(7, 3))
    values[0, 0] = np.nan
    values, parameters = operands(values, {"alpha": np.array([2.0, 3.0, 0.5]), "beta": np.array([3.0, 0.7, 2.0])})
    recorder = _Recorder(native)
    with conftest.native_errstate():
        monkeypatch.setattr(compute, "_native", recorder)
        beta_family.cdf(values, parameters)
    assert not recorder.calls


@pytest.mark.parametrize("policy", ["warn", "raise"])
def test_a_reporting_policy_keeps_the_scipy_cdf(monkeypatch, policy):
    recorder = _Recorder(native)
    monkeypatch.setattr(compute, "_native", recorder)
    with np.errstate(all=policy):
        result = beta_family.cdf(np.full((6, 2), 0.4), {"alpha": np.array([2.0, 3.0]), "beta": np.array([3.0, 2.0])})
    assert not recorder.calls
    assert result.shape == (6, 2)


def test_a_stale_extension_keeps_python_and_a_native_error_is_not_retried(monkeypatch):
    values = np.full((6, 2), 0.4)
    parameters = {"alpha": np.array([2.0, 3.0]), "beta": np.array([3.0, 2.0])}
    calibration = _bounded(years=30)
    with np.errstate(all="ignore"):
        monkeypatch.setattr(compute, "_native", None)
        expected = beta_family.cdf(values, parameters), beta_family.fit_parameters(calibration)
        monkeypatch.setattr(compute, "_native", SimpleNamespace())
        stale = beta_family.cdf(values, parameters), beta_family.fit_parameters(calibration)
        np.testing.assert_array_equal(stale[0], expected[0])
        for stale_array, expected_array in zip(stale[1], expected[1], strict=True):
            np.testing.assert_array_equal(_bits(stale_array), _bits(expected_array))

        def fail(*args: Any) -> None:
            raise ValueError("native failure")

        monkeypatch.setattr(compute, "_native", SimpleNamespace(beta_cdf=fail, beta_parameters=fail))
        with pytest.raises(ValueError, match="native failure"):
            beta_family.cdf(values, parameters)
        with pytest.raises(ValueError, match="native failure"):
            beta_family.fit_parameters(calibration)


def test_a_float32_calibration_keeps_the_numpy_fit(monkeypatch):
    calibration = np.random.default_rng(7).uniform(0.1, 0.9, size=(30, 12)).astype(np.float32)
    rust, python, calls = _rust_and_python(monkeypatch, lambda: beta_family.fit_parameters(calibration))
    assert not calls
    for native_array, python_array in zip(rust, python, strict=True):
        np.testing.assert_array_equal(_bits(native_array), _bits(python_array))


# --- the transform and the surfaces that reach it ------------------------------------------


@pytest.mark.parametrize("zero_handling", ["classic", "center_of_mass", "mean_zero"])
@pytest.mark.parametrize("output_scale", compute.OUTPUT_SCALES)
def test_the_transform_matches_python_on_every_scale_and_zero_handling(monkeypatch, output_scale, zero_handling):
    values = _bounded(years=40)
    # a step that is all 0 and a step that is all 1 report the extreme end they are
    values[:, 3] = 0.0
    values[:, 4] = 1.0
    rust, python, calls = _rust_and_python(
        monkeypatch,
        lambda: compute.transform_fitted_beta(
            values, 1900, 1900, 1939, _MONTHLY, output_scale=output_scale, zero_handling=zero_handling
        ),
    )
    assert _BETA <= calls
    _assert_parity(rust, python)
    # outside the all-0 and all-1 steps, which score the infinite extreme they are on the normal scale, a value is finite
    scored = np.isin(np.arange(12), (3, 4), invert=True) & ~np.isnan(values)
    assert np.isfinite(rust[scored]).all()


def test_supplied_parameters_reach_the_cdf_kernel_but_not_the_fit(monkeypatch):
    values = _bounded(years=40)
    supplied = {
        "alphas": np.linspace(1.5, 6.0, 12),
        "betas": np.linspace(7.0, 2.0, 12),
        "probabilities_of_zero": np.linspace(0.02, 0.2, 12),
        "probabilities_of_one": np.linspace(0.1, 0.01, 12),
    }
    rust, python, calls = _rust_and_python(
        monkeypatch, lambda: compute.transform_fitted_beta(values, 1900, 1900, 1939, _MONTHLY, **supplied)
    )
    assert "beta_cdf" in calls
    assert "beta_parameters" not in calls
    _assert_parity(rust, python)


def test_undefined_masses_leave_their_boundary_values_missing(monkeypatch):
    values = _bounded(years=40)
    zero_mass = np.full(12, 0.05)
    zero_mass[2] = np.nan
    one_mass = np.full(12, 0.04)
    one_mass[5] = np.nan
    rust, python, calls = _rust_and_python(
        monkeypatch,
        lambda: compute.transform_fitted_beta(
            values,
            1900,
            1900,
            1939,
            _MONTHLY,
            np.full(12, 2.0),
            np.full(12, 5.0),
            zero_mass,
            one_mass,
        ),
    )
    assert "beta_cdf" in calls
    _assert_parity(rust, python)
    assert np.isnan(rust[values[:, 2] == 0.0, 2]).all()
    assert np.isnan(rust[values[:, 5] == 1.0, 5]).all()


def test_values_in_the_rounding_band_are_standardized_as_the_boundaries_they_round_to(monkeypatch):
    """The support check tolerates 1e-12 outside [0, 1]; such a value, and -0.0, are placed with the boundary mass."""
    values = _bounded(years=40)
    values[1, 0], values[2, 0], values[3, 0], values[4, 0] = -5e-13, 1.0 + 5e-13, -0.0, 0.0
    rust, python, calls = _rust_and_python(
        monkeypatch, lambda: compute.transform_fitted_beta(values, 1900, 1900, 1939, _MONTHLY)
    )
    assert _BETA <= calls
    _assert_parity(rust, python)


def test_a_masked_series_is_standardized_through_the_kernels(monkeypatch):
    values = np.ma.masked_invalid(_bounded(years=40))
    rust, python, calls = _rust_and_python(
        monkeypatch, lambda: compute.transform_fitted_beta(values, 1900, 1900, 1939, _MONTHLY)
    )
    assert _BETA <= calls
    _assert_parity(np.ma.filled(rust, np.nan), np.ma.filled(python, np.nan))


@pytest.mark.parametrize("cells", [(), (3,)])
def test_standardized_index_matches_python_on_a_series_and_a_block(monkeypatch, cells):
    values = _bounded(years=40, cells=cells)
    # a time-major block is (time, cells, 1); a series is one dimension
    series = values.reshape(-1, cells[0], 1) if cells else values.reshape(-1)
    rust, python, calls = _rust_and_python(
        monkeypatch,
        lambda: indices.standardized_index(
            series,
            3,
            indices.Distribution.beta,
            1900,
            1902,
            1939,
            _MONTHLY,
            aggregation="mean",
            spatial_time_major=bool(cells),
        ),
    )
    assert _BETA <= calls
    _assert_parity(rust, python)
    assert np.nanmax(np.abs(rust)) <= _CLIP


@pytest.mark.parametrize("surface", ["srepi", "standardized_demand_index"])
def test_the_energy_indices_reach_the_beta_kernels(monkeypatch, surface):
    series = np.random.default_rng(0).uniform(0.05, 0.95, 35 * 12)
    series[::11] = 1.0
    series[5::13] = 0.0
    index = getattr(energy, surface)
    rust, python, calls = _rust_and_python(
        monkeypatch,
        lambda: index(
            series, 3, 1985, 1990, 2019, _MONTHLY, distribution=indices.Distribution.beta, aggregation="mean"
        ),
    )
    assert _BETA <= calls
    _assert_parity(rust, python)


# --- the unclipped score ------------------------------------------------------------------------

# a U-shaped fit, a symmetric one, a bell, a large-first-shape one and a small-first-shape one with a large second
_SCORE_SHAPES = [(2.0, 5.0), (0.5, 0.5), (30.0, 20.0), (300.0, 0.3), (0.109, 30.0)]


def _scores_at(alpha: float, beta: float, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The kernel's and SciPy's unclipped normal score of the values whose beta probability is each score's."""
    x = scipy.special.betaincinv(alpha, beta, scipy.special.ndtr(scores))
    x = x[np.isfinite(x) & (x > 0.0) & (x < 1.0)][:, np.newaxis].copy()
    rust = native.beta_cdf(x, np.array([alpha]), np.array([beta]))
    python = scipy.special.betainc(alpha, beta, x)
    with np.errstate(all="ignore"):
        return scipy.special.ndtri(rust), scipy.special.ndtri(python)


@pytest.mark.parametrize(("alpha", "beta"), _SCORE_SHAPES)
def test_the_lower_tail_score_agrees_unclipped_at_any_score(alpha, beta):
    """A probability near 0 keeps its relative accuracy, so the unclipped score agrees (3e-13 measured to -8.3)."""
    rust, python = _scores_at(alpha, beta, np.linspace(-8.0, -3.09, 400))
    assert rust.size > 0
    assert np.isfinite(rust).all()
    assert np.isfinite(python).all()
    _assert_close(rust, python)


@pytest.mark.parametrize(("alpha", "beta"), _SCORE_SHAPES)
def test_the_upper_tail_score_agrees_unclipped_to_2e_9_up_to_a_score_of_5(alpha, beta):
    """A probability near 1 resolves 1.1e-16, which the score magnifies by 1 / phi(z): 6e-10 measured at z = 5, 1e-7 at 6."""
    rust, python = _scores_at(alpha, beta, np.linspace(3.09, 5.0, 400))
    assert rust.size > 0
    assert np.isfinite(rust).all()
    assert np.isfinite(python).all()
    np.testing.assert_allclose(rust, python, rtol=0.0, atol=2e-9)


@pytest.mark.parametrize(("x", "saturated"), [(0.99999, 1.0), (1e-160, 0.0)])
def test_the_kernel_saturates_in_both_tails_as_scipy_does(x, saturated):
    """SciPy gives exactly 1 in the upper tail and 0 for the denormal CDF of the lower tail, here at (2, 5)."""
    column = np.array([[x]])
    rust = native.beta_cdf(column, np.array([2.0]), np.array([5.0]))
    python = scipy.special.betainc(2.0, 5.0, column)
    assert python[0, 0] == saturated
    np.testing.assert_array_equal(_bits(rust), _bits(python))


def test_the_unclipped_transform_scores_a_saturated_probability_infinite_as_scipy_does(monkeypatch):
    """``transform_fitted_beta`` does not clip, so a one-ulp saturation would show as a finite score (8.2, -38.2)."""
    values = _bounded(years=40)
    values[:, 0] = 0.99999
    values[:, 1] = 1e-160
    rust, python, calls = _rust_and_python(
        monkeypatch,
        lambda: compute.transform_fitted_beta(
            values, 1900, 1900, 1939, _MONTHLY, np.full(12, 2.0), np.full(12, 5.0), np.zeros(12), np.zeros(12)
        ),
    )
    assert "beta_cdf" in calls
    assert np.isposinf(rust[:, 0]).all()
    assert np.isneginf(rust[:, 1]).all()
    _assert_parity(rust, python)


# --- the binding -----------------------------------------------------------------------------


def test_the_binding_rejects_a_parameter_of_the_wrong_length():
    with pytest.raises(ValueError, match="alphas"):
        native.beta_cdf(np.ones((3, 2)), np.ones(1), np.ones(2))
    with pytest.raises(ValueError, match="betas"):
        native.beta_cdf(np.ones((3, 2)), np.ones(2), np.ones(3))


@pytest.mark.parametrize("shape", [(0, 12), (10, 0)])
def test_the_binding_accepts_an_empty_block(shape):
    probabilities = native.beta_cdf(np.empty(shape), np.ones(shape[1]), np.ones(shape[1]))
    assert probabilities.shape == shape
    fit = native.beta_parameters(np.empty(shape))
    assert all(array.shape == (shape[1],) for array in fit)


def test_the_binding_returns_its_own_float64_arrays_and_leaves_its_inputs_alone():
    values = np.asfortranarray(np.random.default_rng(5).uniform(size=(20, 6)))
    alphas, betas = np.linspace(1.0, 4.0, 6), np.linspace(3.0, 1.0, 6)
    before = values.copy(), alphas.copy(), betas.copy()
    probabilities = native.beta_cdf(values, alphas, betas)
    assert probabilities.dtype == np.float64
    assert probabilities.flags.writeable
    assert not np.shares_memory(probabilities, values)
    for after, original in zip((values, alphas, betas), before, strict=True):
        np.testing.assert_array_equal(_bits(after), _bits(original))
    reversed_input = native.beta_cdf(values[::-1], alphas, betas)
    np.testing.assert_array_equal(_bits(reversed_input), _bits(probabilities[::-1]))


@pytest.mark.parametrize("argument", [0, 1, 2])
def test_the_binding_rejects_unaligned_inputs(argument):
    arguments = [np.full((4, 4), 0.5), np.ones(4), np.ones(4)]
    original = arguments[argument]
    arguments[argument] = np.ndarray(original.shape, dtype=np.float64, buffer=bytearray(original.nbytes + 1), offset=1)
    with pytest.raises(ValueError, match="unaligned float64 array"):
        native.beta_cdf(*arguments)
