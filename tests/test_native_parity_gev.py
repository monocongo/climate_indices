"""Parity of the Rust generalized extreme-value (GEV) fit with Python (#1864).

SPEI with the GEV runs its L-moment fit through ``gev_parameters`` when the extension is built. The CDF stays NumPy:
a Rust block CDF measured slower than the NumPy one (see ``climate_indices._distributions.gev``), so no CDF kernel
exists to compare. Each case runs once through the Rust fit, proved by the recorder, and once through the
pure-Python reference, at ``rtol = atol = 1e-10`` with matching NaN positions. The one column whose location
subtracts two terms of the size of ``lambda_1`` near unit L-skewness carries a ``1e-14 * |lambda_1|`` cancellation
floor as well, as ``gev.rs`` states.

Skipped when the extension is not built, unless ``CLIMATE_INDICES_REQUIRE_NATIVE=1`` is set, as in CI's native legs
(see ``test_native_parity.py``).
"""

import logging
import warnings
from types import ModuleType

import numpy as np
import pytest

from climate_indices import _distributions, compute, lmoments, suitability
from climate_indices.drought import indices
from tests import conftest
from tests.test_native_parity import _DATA_START, ATOL, RTOL, _assert_parity, _Recorder, _rust_and_python, _with_zeros
from tests.test_native_parity_distributions import _spatial_block, _spei

native = conftest.import_native()

_GEV = {"gev_parameters"}
_MONTHLY = compute.Periodicity.monthly
_GEV_DISTRIBUTION = indices.Distribution.gev


# --- SPEI ----------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1, 3, 6, 12, 24])
def test_spei_gev_at_several_scales(monkeypatch, precips_mm_monthly, pet_thornthwaite_mm, scale):
    run = _spei(precips_mm_monthly, pet_thornthwaite_mm, scale, _GEV_DISTRIBUTION)
    rust, python, calls = _rust_and_python(monkeypatch, run)
    # only the fit is native: the GEV CDF and the inverse normal stay NumPy and SciPy
    assert calls == _GEV
    _assert_parity(rust, python)
    assert np.isfinite(python[scale - 1 :]).any()


@pytest.mark.parametrize("output_scale", ["probability", "bounded"])
def test_spei_gev_output_scales(monkeypatch, precips_mm_monthly, pet_thornthwaite_mm, output_scale):
    run = _spei(precips_mm_monthly, pet_thornthwaite_mm, 3, _GEV_DISTRIBUTION, output_scale=output_scale)
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == _GEV
    _assert_parity(rust, python)


def test_spei_gev_with_zero_precipitation(
    monkeypatch, precips_mm_monthly, pet_thornthwaite_mm, data_year_start_monthly, data_year_end_monthly
):
    """SPEI keeps zeros as ordinary values in its GEV fit, so a dry series is parity-tested too."""
    dry = _with_zeros(precips_mm_monthly, 0.3, seed=16)
    run = lambda: indices.spei(  # noqa: E731
        dry,
        pet_thornthwaite_mm,
        3,
        _GEV_DISTRIBUTION,
        _MONTHLY,
        data_year_start_monthly,
        data_year_start_monthly,
        data_year_end_monthly,
    )
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == _GEV
    _assert_parity(rust, python)


def test_spei_gev_spatial_block(monkeypatch, precips_mm_monthly, pet_thornthwaite_mm):
    precips = _spatial_block(precips_mm_monthly, 22)
    pet = pet_thornthwaite_mm.flatten()[:, None, None] * np.ones((1, 3, 4))
    run = lambda: indices.spei(  # noqa: E731
        precips, pet, 3, _GEV_DISTRIBUTION, _MONTHLY, _DATA_START, 1981, 2010, spatial_time_major=True
    )
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == _GEV | {"trailing_sum"}
    _assert_parity(rust, python)


def test_spei_gev_with_missing_values_in_the_calibration_window(monkeypatch, precips_mm_monthly, pet_thornthwaite_mm):
    """NaN is missing: scattered gaps, and one calendar month with no observation at all."""
    gappy = precips_mm_monthly.copy()
    gappy[np.random.default_rng(31).random(gappy.shape) < 0.2] = np.nan
    gappy[:, 5] = np.nan
    run = _spei(gappy, pet_thornthwaite_mm, 3, _GEV_DISTRIBUTION)
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == _GEV
    _assert_parity(rust, python)
    # the all-missing month has no fit, so SPEI is missing there on both backends
    assert np.isnan(python.reshape(-1, 12)[:, 5]).all()
    assert np.isfinite(python).any()


# --- the fit against the Python L-moment fits ---------------------------------------


def _ramp_with_l_skewness(target: float, length: int = 40) -> np.ndarray:
    """A ``1..length`` ramp whose last value is raised until its sample L-skewness is ``target``."""
    low, high = 0.0, 1e15
    ramp = np.arange(1.0, length + 1.0)
    for _ in range(200):
        bump = np.sqrt(low * high) if low > 0.0 else high * 1e-30
        sample = ramp.copy()
        sample[-1] += bump
        if lmoments.samlmu(sample)[2] < abs(target):
            low = bump
        else:
            high = bump
    sample = ramp.copy()
    sample[-1] += high
    return (-1.0 if target < 0.0 else 1.0) * sample


_GUMBEL_L_SKEWNESS = 2.0 * np.log2(3.0) - 3.0
# the Gumbel and its neighbours (the location term's series for |k| < 1e-2), the interior, and both near-unit tails
_L_SKEWNESS_TARGETS = [
    *(_GUMBEL_L_SKEWNESS + offset for offset in (0.0, 1e-12, -1e-12, 1e-6, -1e-6, 1e-3, -1e-3, 5e-3, -5e-3, 2e-2)),
    *(-0.99, -0.9, -0.5, -0.1, 0.0, 0.05, 0.3, 0.5, 0.7, 0.9, 0.99),
    *(1.0 - 1e-4, 1.0 - 1e-8, 1.0 - 1e-11, -(1.0 - 1e-4), -(1.0 - 1e-8)),
]


def test_fit_matches_python_across_the_shape_branches():
    """Each column targets one L-skewness, so every branch of the shape solver and location term is reached."""
    block = np.column_stack([_ramp_with_l_skewness(target) for target in _L_SKEWNESS_TARGETS])
    achieved = lmoments.samlmu(block)[2]
    np.testing.assert_allclose(achieved, _L_SKEWNESS_TARGETS, rtol=0.0, atol=1e-9)

    locs, scales, shapes, valid = lmoments.fit_gev_spatial(block)
    rust_locs, rust_scales, rust_shapes, rust_valid = native.gev_parameters(block)
    assert valid.all()
    np.testing.assert_array_equal(rust_valid, valid)
    # the series of the location term, the upper-gap branch of the shape solver, and both signs of k
    assert (np.abs(shapes) < 1e-2).sum() >= 4
    assert (shapes < -0.5).any()
    assert (shapes > 1.0).any()
    assert shapes.min() > -1.0
    # a scale near the lower bound is tiny against the absolute tolerance, so scale and shape are held to the
    # relative one alone
    np.testing.assert_allclose(rust_scales, scales, rtol=RTOL, atol=0.0)
    np.testing.assert_allclose(rust_shapes, shapes, rtol=RTOL, atol=0.0)
    # loc = lambda_1 - scale (1 - Gamma(1 + k)) / k subtracts two terms of the size of lambda_1, and as k nears -1
    # Gamma(1 + k) reaches 1e11, so lambda_1 does too while loc stays near 10. Each backend then lands on a grid of
    # a few ulp of lambda_1 (scipy.special.gamma against exp(lgam) differ by about 2e-15 there, and neither is
    # closer to the truth), so loc is held to the parity tolerance plus that cancellation floor.
    floor = 1e-14 * np.abs(lmoments.samlmu(block)[0])
    assert floor.max() > 1e-3, "the sweep must reach the cancelling region"
    np.testing.assert_array_less(np.abs(rust_locs - locs), RTOL * np.abs(locs) + ATOL + floor)
    # the negative-stride and Fortran-ordered views reach the same fit as the contiguous block
    expected = rust_locs, rust_scales, rust_shapes, rust_valid
    for view in (block[::-1], np.asfortranarray(block[::-1])):
        for actual, wanted in zip(native.gev_parameters(view), expected, strict=True):
            np.testing.assert_array_equal(actual, wanted)


def _skewed_symmetric_and_tied_block() -> np.ndarray:
    rng = np.random.default_rng(1864)
    skewed = rng.gamma(2.0, 30.0, size=40) - 20.0
    symmetric = rng.normal(100.0, 25.0, size=40)
    tied = rng.integers(0, 6, size=40).astype(float)
    negative = -rng.gamma(0.7, 12.0, size=40)
    return np.column_stack([skewed, symmetric, tied, negative, np.round(skewed, -1)])


def test_fit_matches_python_on_skewed_symmetric_and_tied_samples():
    block = _skewed_symmetric_and_tied_block()
    expected = lmoments.fit_gev_spatial(block)
    assert expected[3].all()
    for ours, wanted in zip(native.gev_parameters(block), expected, strict=True):
        _assert_parity(np.asarray(ours), wanted)


def test_fit_matches_python_per_series_as_well_as_per_block():
    """``lmoments.fit_gev`` is what the per-step Python loop runs; it agrees with the kernel column by column."""
    block = _skewed_symmetric_and_tied_block()
    locs, scales, shapes, valid = native.gev_parameters(block)
    assert valid.all()
    for column in range(block.shape[1]):
        fitted = lmoments.fit_gev(block[:, column])
        for ours, name in ((locs, "loc"), (scales, "scale"), (shapes, "shape")):
            np.testing.assert_allclose(ours[column], fitted[name], rtol=RTOL, atol=ATOL)


def test_fit_rejects_invalid_columns_as_python_does():
    """Unusable L-moments (|t3| >= 1, constant, infinite, short, -0.0, a zero second L-moment) match Python."""
    indices_ = np.arange(40)
    padding = np.full(36, np.nan)
    block = np.column_stack(
        [
            np.r_[0.0, 0.0, 0.0, 1.0, padding],  # four values with all the weight on the largest: tau_3 = 1
            np.r_[0.0, 1.0, 1.0, 1.0, padding],  # tau_3 = -1
            np.full(40, 990.1),
            np.where(indices_ == 0, np.inf, indices_.astype(float)),
            np.where(indices_ == 0, -np.inf, indices_.astype(float)),
            np.where(indices_ < 3, indices_.astype(float), np.nan),
            np.full(40, -0.0),
            np.where(indices_ % 2 == 0, -0.0, 0.0),
            np.full(40, np.nan),
        ]
    )
    locs, scales, shapes, valid = lmoments.fit_gev_spatial(block)
    rust_locs, rust_scales, rust_shapes, rust_valid = native.gev_parameters(block)
    assert [lmoments.samlmu(block[:, column])[2] for column in range(2)] == [1.0, -1.0]
    assert not valid.any()
    np.testing.assert_array_equal(rust_valid, valid)
    for ours, wanted in zip((rust_locs, rust_scales, rust_shapes), (locs, scales, shapes), strict=True):
        np.testing.assert_array_equal(ours, wanted)
        assert not ours.any()


def test_fit_keeps_a_valid_column_between_invalid_ones():
    good = _skewed_symmetric_and_tied_block()[:, :1]
    block = np.column_stack([np.full(40, 3.0), good, np.full(40, np.nan), good])
    expected = lmoments.fit_gev_spatial(block)
    actual = native.gev_parameters(block)
    np.testing.assert_array_equal(actual[3], [False, True, False, True])
    for ours, wanted in zip(actual, expected, strict=True):
        _assert_parity(np.asarray(ours), wanted)


@pytest.mark.parametrize("fraction", [0.1, 0.5, 0.9])
def test_fit_treats_nan_as_missing_across_gap_fractions(fraction):
    rng = np.random.default_rng(32)
    block = rng.gamma(3.0, 20.0, size=(40, 30)) - 30.0
    block[rng.random(block.shape) < fraction] = np.nan
    expected = lmoments.fit_gev_spatial(block)
    assert expected[3].any(), "some columns must keep the four observations a fit needs"
    for ours, wanted in zip(native.gev_parameters(block), expected, strict=True):
        _assert_parity(np.asarray(ours), wanted)


# --- failed fits ---------------------------------------------------------------------


def _failing_gev_block(precips_mm_monthly: np.ndarray) -> np.ndarray:
    """Eleven of twelve calendar months fail: nine missing, one constant, one with two valid values."""
    block = precips_mm_monthly.copy()
    block[:, :9] = np.nan
    block[:, 9] = 7.0
    block[:, 10] = np.nan
    block[[90, 91], 10] = [1.0, 2.0]
    return block


@pytest.mark.parametrize("spatial", [False, True], ids=["monthly-series", "spatial-block"])
def test_failed_fit_counts_and_warning_events_match(monkeypatch, caplog, precips_mm_monthly, spatial):
    """The failed-fit count behind the high-failure-rate warning, and the events it emits, agree."""
    block = _failing_gev_block(precips_mm_monthly)
    if spatial:
        block = block[:, :, None] * np.ones((1, 1, 3))
    strategy = compute._default_fallback_strategy
    seen: list[tuple[int, int]] = []
    original = strategy.should_warn_high_failure_rate

    def spy(failed: int, total: int) -> bool:
        seen.append((failed, total))
        return original(failed, total)

    monkeypatch.setattr(strategy, "should_warn_high_failure_rate", spy)
    caplog.set_level(logging.WARNING)

    def run() -> tuple[np.ndarray, list[tuple[int, int]], list[tuple[str, str]]]:
        seen.clear()
        caplog.clear()
        parameters = np.stack(compute.gev_parameters(block, _DATA_START, 1981, 2010, _MONTHLY))
        events = [
            (record.levelname, str(record.msg.get("event")))
            for record in caplog.records
            if isinstance(record.msg, dict) and record.name != "climate_indices.lmoments"
        ]
        return parameters, list(seen), events

    recorder = _Recorder(native)
    with conftest.native_errstate({"gev_parameters"}):
        monkeypatch.setattr(compute, "_native", recorder)
        rust, rust_counts, rust_events = run()
        monkeypatch.setattr(compute, "_native", None)
        python, python_counts, python_events = run()
    assert recorder.calls == _GEV
    expected_total = block[0].size
    assert python_counts == [(11 * (expected_total // 12), expected_total)]
    assert rust_counts == python_counts
    assert rust_events == python_events
    assert any(event == "high_fitting_failure_rate" for _, event in python_events), "the case must trigger the warning"
    # a step that cannot be fitted has zeros for all three parameters
    assert not python[:, :9].any()
    _assert_parity(rust, python)


@pytest.mark.parametrize("spatial", [False, True], ids=["monthly-series", "spatial-block"])
def test_failures_below_the_high_rate_threshold_are_summarized(monkeypatch, caplog, precips_mm_monthly, spatial):
    """One failed calendar month logs a single summary event on both backends.

    The Rust fit writes none of the per-step ``climate_indices.lmoments`` records,
    so the summary is the only diagnostic for an isolated failure.
    """
    block = precips_mm_monthly.copy()
    block[:, 3] = np.nan
    if spatial:
        block = block[:, :, None] * np.ones((1, 1, 3))
    caplog.set_level(logging.WARNING)

    def summaries() -> list[dict]:
        caplog.clear()
        compute.gev_parameters(block, _DATA_START, 1981, 2010, _MONTHLY)
        return [
            record.msg
            for record in caplog.records
            if isinstance(record.msg, dict) and record.msg.get("event") == "distribution_fitting_failures"
        ]

    recorder = _Recorder(native)
    with conftest.native_errstate({"gev_parameters"}):
        monkeypatch.setattr(compute, "_native", recorder)
        rust = summaries()
        monkeypatch.setattr(compute, "_native", None)
        python = summaries()
    assert recorder.calls == _GEV
    cells = block[0].size // 12
    for events in (rust, python):
        assert len(events) == 1
        assert (events[0]["failure_count"], events[0]["total_count"]) == (cells, 12 * cells)


# --- routing -------------------------------------------------------------------------


@pytest.mark.parametrize("bad_value", [np.inf, -np.inf, 1.7e308, 1e101, np.nextafter(1e100, np.inf)])
def test_unbounded_calibration_values_keep_the_python_fit(monkeypatch, precips_mm_monthly, bad_value):
    """An infinity, an overflowing weight, or the first float past 1e100 keeps the Python fit.

    The guard is conservative: anything past 1e100 stays on Python, overflowing or not, and the bound itself is
    admitted (``test_the_bound_is_open_at_one_e_100``).
    """
    values = precips_mm_monthly.copy()
    values[90, 3] = bad_value
    recorder = _Recorder(native)
    monkeypatch.setattr(compute, "_native", recorder)
    with np.errstate(all="ignore"):
        compute.gev_parameters(values, _DATA_START, 1981, 2010, _MONTHLY)
    assert not recorder.calls


@pytest.mark.parametrize("bound_value", [1e99, 1e100], ids=["inside", "at-the-bound"])
def test_the_bound_is_open_at_one_e_100(monkeypatch, precips_mm_monthly, bound_value):
    """The largest values the gate admits, the bound included, reach the kernel and give the Python fit.

    Row 90 is 1985, inside the 1981-2010 calibration window, so the outlier enters the fit. It pushes step 3's
    L-skewness to within 2e-15 of 1, where ``fit_gev`` raises, so the check covers the failed-step zeros at the
    edge of the gate as well as the eleven ordinary steps.
    """
    values = precips_mm_monthly.copy()
    values[90, 3] = bound_value
    rust, python, calls = _rust_and_python(
        monkeypatch, lambda: compute.gev_parameters(values, _DATA_START, 1981, 2010, _MONTHLY)
    )
    assert calls == _GEV
    for rust_parameter, python_parameter in zip(rust, python, strict=True):
        _assert_parity(rust_parameter, python_parameter)
    assert python[1][3] == 0.0, "the outlier step is a failed fit, with zero parameters"


def test_float32_and_masked_blocks_keep_the_python_fit(monkeypatch, precips_mm_monthly):
    recorder = _Recorder(native)
    monkeypatch.setattr(compute, "_native", recorder)
    with np.errstate(all="ignore"):
        compute.gev_parameters(precips_mm_monthly.astype(np.float32), _DATA_START, 1981, 2010, _MONTHLY)
        compute.gev_parameters(np.ma.masked_less(precips_mm_monthly, 1.0), _DATA_START, 1981, 2010, _MONTHLY)
    assert not recorder.calls


def test_numpy_error_policy_keeps_the_python_fit(monkeypatch, precips_mm_monthly):
    recorder = _Recorder(native)
    monkeypatch.setattr(compute, "_native", recorder)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compute.gev_parameters(precips_mm_monthly, _DATA_START, 1981, 2010, _MONTHLY)
    assert not recorder.calls, "the default NumPy error policy is not all-ignore"


def test_a_stale_extension_without_the_kernel_keeps_the_python_fit(monkeypatch, precips_mm_monthly):
    """An installed extension that predates ``gev_parameters`` declines the call instead of raising."""
    stale = ModuleType("climate_indices._native")
    assert not hasattr(stale, "gev_parameters")
    monkeypatch.setattr(compute, "_native", stale)
    with np.errstate(all="ignore"):
        locs, scales, shapes = compute.gev_parameters(precips_mm_monthly, _DATA_START, 1981, 2010, _MONTHLY)
    monkeypatch.setattr(compute, "_native", None)
    with np.errstate(all="ignore"):
        expected = compute.gev_parameters(precips_mm_monthly, _DATA_START, 1981, 2010, _MONTHLY)
    for actual, wanted in zip((locs, scales, shapes), expected, strict=True):
        np.testing.assert_array_equal(actual, wanted)


def test_the_gev_cdf_has_no_kernel_and_never_reaches_the_extension(monkeypatch, precips_mm_monthly):
    """The CDF stays NumPy, so a supplied-parameter transform records no kernel at all."""
    parameters = [np.array(a) for a in compute.gev_parameters(precips_mm_monthly, _DATA_START, 1981, 2010, _MONTHLY)]
    assert not hasattr(native, "gev_cdf")
    recorder = _Recorder(native)
    with conftest.native_errstate():
        monkeypatch.setattr(compute, "_native", recorder)
        rust = compute.transform_fitted_gev(precips_mm_monthly, _DATA_START, 1981, 2010, _MONTHLY, *parameters)
        monkeypatch.setattr(compute, "_native", None)
        python = compute.transform_fitted_gev(precips_mm_monthly, _DATA_START, 1981, 2010, _MONTHLY, *parameters)
    assert not recorder.calls
    _assert_parity(rust, python)


def test_fit_parameters_returns_the_same_counts_on_both_backends(monkeypatch, precips_mm_monthly):
    """``fit_parameters`` is the seam: parameters, failed count and fits tried agree for every block rank."""
    series = _failing_gev_block(precips_mm_monthly)
    cells = series[:, :, None] * np.ones((1, 1, 2))
    window = slice(86, 116)
    for block in (series[window], cells[window]):
        recorder = _Recorder(native)
        with conftest.native_errstate({"gev_parameters"}):
            monkeypatch.setattr(compute, "_native", recorder)
            rust = _distributions.gev.fit_parameters(block, 12)
            monkeypatch.setattr(compute, "_native", None)
            python = _distributions.gev.fit_parameters(block, 12)
        assert recorder.calls == _GEV
        assert rust[3:] == python[3:]
        assert python[3] == 11 * (block[0].size // 12)
        for ours, wanted in zip(rust[:3], python[:3], strict=True):
            _assert_parity(ours, wanted)


# --- suitability ---------------------------------------------------------------------


def _compare_gev(precips_mm_monthly, pet_thornthwaite_mm, **kwargs):
    return suitability.compare_distributions(
        precips_mm_monthly.flatten(),
        3,
        index="spei",
        pet_mm=pet_thornthwaite_mm.flatten(),
        candidates=(_GEV_DISTRIBUTION,),
        data_start_year=_DATA_START,
        calibration_year_initial=1981,
        calibration_year_final=2010,
        periodicity=_MONTHLY,
        **kwargs,
    )


def test_suitability_fits_the_gev_candidate_through_the_kernel(monkeypatch, precips_mm_monthly, pet_thornthwaite_mm):
    """``suitability`` fits its candidate with ``fit_parameters``, so a native build reaches ``gev_parameters``."""
    rust, python, calls = _rust_and_python(
        monkeypatch, lambda: _compare_gev(precips_mm_monthly, pet_thornthwaite_mm, n_bootstrap=0)
    )
    assert calls == _GEV
    assert rust.goodness_of_fit is not None
    assert python.goodness_of_fit is not None
    for field in ("ks_statistic", "ks_p_value_naive", "ad_statistic"):
        _assert_parity(getattr(rust.goodness_of_fit, field), getattr(python.goodness_of_fit, field))
    _assert_parity(rust.log_likelihood, python.log_likelihood)
    # most steps score a finite statistic, so the comparison above is of numbers and not of missing values
    assert np.count_nonzero(np.isfinite(python.goodness_of_fit.ks_statistic)) >= 6


def test_the_gev_bootstrap_agrees_across_backends(monkeypatch, precips_mm_monthly, pet_thornthwaite_mm):
    """A refit per replicate can reach the kernel, so the bootstrap p-values are compared on both backends."""
    rust, python, calls = _rust_and_python(
        monkeypatch, lambda: _compare_gev(precips_mm_monthly, pet_thornthwaite_mm, n_bootstrap=9, seed=7)
    )
    assert "gev_parameters" in calls
    # A p-value is a replicate count, and a replicate whose statistic lands within the kernel's 1e-10 of the
    # observed one may count on one backend and not the other, so one replicate of slack is allowed. P-values are
    # k / 10, and in floating point 0.4 - 0.3 and 0.8 - 0.7 exceed 1 / 10, so the bound carries a rounding margin.
    slack = 1.0 / 10.0 + 1e-12
    for field in ("ks_p_value_bootstrap", "ad_p_value_bootstrap"):
        difference = np.abs(getattr(rust.goodness_of_fit, field) - getattr(python.goodness_of_fit, field))
        # a NaN difference is dropped, so pin that some cell is still compared and that neither backend alone is NaN
        assert np.isfinite(difference).any(), f"{field} compares no cell"
        np.testing.assert_array_equal(
            np.isnan(getattr(rust.goodness_of_fit, field)), np.isnan(getattr(python.goodness_of_fit, field))
        )
        assert np.all(difference[np.isfinite(difference)] <= slack), field
    _assert_parity(rust.goodness_of_fit.bootstrap_failed_share, python.goodness_of_fit.bootstrap_failed_share)
