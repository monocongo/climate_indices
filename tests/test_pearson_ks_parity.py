"""Batched Pearson goodness-of-fit statistics and unchanged warning decisions."""

import functools
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.stats

from climate_indices import compute
from climate_indices.exceptions import GoodnessOfFitWarning
from tests import conftest


def _check(values, locs, scales, skews):
    """Run the goodness-of-fit check as ``compute.pearson_parameters`` does."""
    compute._check_goodness_of_fit(
        compute.Distribution.pearson,
        "Pearson Type III",
        values,
        {"loc": locs, "scale": scales, "skew": skews},
        functools.partial(compute._native_pearson_ks_statistics, values, locs, scales, skews),
    )


@pytest.mark.parametrize("rows", [0, 1, 35, 1000])
def test_statistics_match_scipy_with_missing_zero_and_invalid_parameters(monkeypatch, rows):
    native = conftest.import_native()
    rng = np.random.default_rng(1281)
    values = rng.normal(60.0, 30.0, (rows, 12))
    values.reshape(-1)[::13] = np.nan
    values.reshape(-1)[::17] = 0.0
    if rows:
        values[0, 0] = np.inf
        values[0, 1] = -np.inf
    locs = np.full(12, 60.0)
    scales = np.full(12, 30.0)
    skews = np.array([-2.0, 2.0, 0.0, 1.5e-5, 1.6e-5, -1.6e-5, 1e-10, np.nan, 1.0, 0.0, 0.0, 0.0])
    scales[8:10] = [0.0, np.inf]
    locs[10:] = [np.inf, np.nan]
    with np.errstate(all="ignore"):
        rust = native.pearson_ks_statistics(values, skews, locs, scales)
        monkeypatch.setattr(compute, "_native", None)
        python = compute._pearson_ks_statistics(values, locs, scales, skews)
    np.testing.assert_array_equal(np.isnan(rust), np.isnan(python))
    np.testing.assert_allclose(rust, python, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("poor", [False, True])
def test_warning_text_categories_and_metadata_match(monkeypatch, poor):
    native = conftest.import_native()
    values = np.random.default_rng(1281).normal(60.0, 30.0, (35, 12))
    if poor:
        values[:] = 1000.0
    locs, scales, skews = np.full(12, 60.0), np.full(12, 30.0), np.zeros(12)
    outcomes = []
    for backend in (native, None):
        monkeypatch.setattr(compute, "_native", backend)
        with warnings.catch_warnings(record=True) as caught, np.errstate(all="ignore"):
            warnings.simplefilter("always")
            _check(values=values, locs=locs, scales=scales, skews=skews)
        outcomes.append([(item.category, str(item.message), vars(item.message)) for item in caught])
    assert outcomes[0] == outcomes[1]
    if poor:
        assert outcomes[0]


@pytest.mark.parametrize("use_native", [False, True], ids=["scipy", "native"])
def test_steps_with_unusable_parameters_or_no_valid_values_are_skipped(monkeypatch, use_native):
    """Only the usable steps are tested, with or without the native statistics (#1792)."""
    recorder = conftest.NativeRecorder(conftest.import_native()) if use_native else None
    monkeypatch.setattr(compute, "_native", recorder)
    columns = 12
    values = np.full((40, columns), 1000.0)  # a poor fit wherever the parameters are usable
    values[:, 0] = np.nan
    values[:, 1] = 0.0
    locs, scales, skews = np.full(columns, 60.0), np.full(columns, 30.0), np.zeros(columns)
    locs[2] = scales[2] = skews[2] = 0.0  # a failed fit is marked by all-zero parameters
    locs[3] = np.inf
    scales[4:7] = [0.0, np.inf, -1.0]
    skews[7] = np.nan
    usable = columns - 8  # columns 8-11
    exact_test_sample_sizes = []
    original_p_value = compute._ks_poor_fit_p_value

    def p_value(*, sorted_values, cdf_values):
        exact_test_sample_sizes.append(sorted_values.size)
        return original_p_value(sorted_values=sorted_values, cdf_values=cdf_values)

    monkeypatch.setattr(compute, "_ks_poor_fit_p_value", p_value)
    with np.errstate(all="ignore"), pytest.warns(GoodnessOfFitWarning) as caught:
        _check(values=values, locs=locs, scales=scales, skews=skews)
    if recorder is not None:
        assert "pearson_ks_statistics" in recorder.calls
    assert exact_test_sample_sizes == [values.shape[0]] * usable
    assert len(caught) == 1
    warning = caught[0].message
    assert isinstance(warning, GoodnessOfFitWarning)
    assert warning.poor_fit_count == usable
    assert warning.total_steps == columns


@pytest.mark.parametrize("policy", ["warn", "raise"])
def test_special_reporting_policy_keeps_the_warning_decision(monkeypatch, policy):
    """The K-S kernel declines a reporting ``scipy.special`` policy, and the check decides as without one."""
    native = conftest.import_native()
    size = 2000
    values = scipy.stats.norm.ppf((np.arange(size) + 0.5) / size)
    values[[0, -1]] = [-50.0, 50.0]
    l2 = np.sum((2 * np.arange(1, size + 1) - size - 1) * values) / (size * (size - 1))
    # a good fit whose tails underflow, and a poor one that does not: normal quantiles moved off the location
    values = np.column_stack([values, scipy.stats.norm.ppf((np.arange(size) + 0.5) / size) + 0.1])
    scales = np.array([l2 * np.sqrt(np.pi), 1.0])
    outcomes = []
    for backend in (native, None):
        recorder = conftest.NativeRecorder(backend) if backend is not None else None
        monkeypatch.setattr(compute, "_native", recorder)
        with (
            warnings.catch_warnings(record=True) as caught,
            np.errstate(all="ignore"),
            scipy.special.errstate(underflow=policy),
        ):
            warnings.simplefilter("always")
            _check(values=values, locs=np.zeros(2), scales=scales, skews=np.zeros(2))
        if recorder is not None:
            assert "pearson_ks_statistics" not in recorder.calls
        outcomes.append([str(item.message) for item in caught if item.category is GoodnessOfFitWarning])
    assert len(outcomes[0]) == 1
    assert "for 1 of 2 time steps" in outcomes[0][0]
    assert outcomes[0] == outcomes[1]


def test_near_threshold_keeps_oracle_cdf(monkeypatch):
    values = np.linspace(1.0, 100.0, 35).reshape(-1, 1)
    critical = compute._ks_critical_value(35)
    monkeypatch.setattr(
        compute, "_native", SimpleNamespace(pearson_ks_statistics=lambda *args: np.array([critical - 1e-12]))
    )
    original = scipy.stats.pearson3.cdf
    calls = []

    def cdf(*args, **kwargs):
        calls.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(scipy.stats.pearson3, "cdf", cdf)
    with np.errstate(all="ignore"):
        _check(values=values, locs=np.full(1, 50.0), scales=np.full(1, 30.0), skews=np.zeros(1))
    assert len(calls) == 1


def test_native_failure_is_not_swallowed_by_gof_exception_handler(monkeypatch):
    def fail(*args):
        raise RuntimeError("native failure")

    monkeypatch.setattr(compute, "_native", SimpleNamespace(pearson_ks_statistics=fail))
    with np.errstate(all="ignore"), pytest.raises(RuntimeError, match="native failure"):
        _check(values=np.ones((35, 1)), locs=np.ones(1), scales=np.ones(1), skews=np.zeros(1))
