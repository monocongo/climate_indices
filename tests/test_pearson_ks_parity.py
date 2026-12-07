"""Batched Pearson goodness-of-fit statistics and unchanged warning decisions."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.stats

from climate_indices import compute
from climate_indices.exceptions import GoodnessOfFitWarning
from tests import conftest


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
            compute._check_goodness_of_fit_pearson(calibration_values=values, locs=locs, scales=scales, skews=skews)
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
    cdf_sample_sizes = []
    original_cdf = scipy.stats.pearson3.cdf

    def cdf(sample, skew, *, loc, scale):
        cdf_sample_sizes.append(sample.size)
        return original_cdf(sample, skew, loc=loc, scale=scale)

    monkeypatch.setattr(scipy.stats.pearson3, "cdf", cdf)
    with np.errstate(all="ignore"), pytest.warns(GoodnessOfFitWarning) as caught:
        compute._check_goodness_of_fit_pearson(calibration_values=values, locs=locs, scales=scales, skews=skews)
    if recorder is not None:
        assert "pearson_ks_statistics" in recorder.calls
    assert cdf_sample_sizes == [values.shape[0]] * usable
    assert len(caught) == 1
    warning = caught[0].message
    assert isinstance(warning, GoodnessOfFitWarning)
    assert warning.poor_fit_count == usable
    assert warning.total_steps == columns


@pytest.mark.parametrize("policy", ["warn", "raise"])
def test_special_reporting_policy_keeps_scipy(monkeypatch, policy):
    native = conftest.import_native()
    size = 2000
    values = scipy.stats.norm.ppf((np.arange(size) + 0.5) / size)
    values[[0, -1]] = [-50.0, 50.0]
    l2 = np.sum((2 * np.arange(1, size + 1) - size - 1) * values) / (size * (size - 1))
    scales = np.array([l2 * np.sqrt(np.pi)])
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
            compute._check_goodness_of_fit_pearson(
                calibration_values=values[:, None], locs=np.zeros(1), scales=scales, skews=np.zeros(1)
            )
        if recorder is not None:
            assert "pearson_ks_statistics" not in recorder.calls
        outcomes.append([(item.category, str(item.message)) for item in caught])
    assert outcomes[0] == outcomes[1]
    if policy == "warn":
        assert any(category is scipy.special.SpecialFunctionWarning for category, _ in outcomes[0])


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
        compute._check_goodness_of_fit_pearson(
            calibration_values=values, locs=np.full(1, 50.0), scales=np.full(1, 30.0), skews=np.zeros(1)
        )
    assert len(calls) == 1


def test_native_failure_is_not_swallowed_by_gof_exception_handler(monkeypatch):
    def fail(*args):
        raise RuntimeError("native failure")

    monkeypatch.setattr(compute, "_native", SimpleNamespace(pearson_ks_statistics=fail))
    with np.errstate(all="ignore"), pytest.raises(RuntimeError, match="native failure"):
        compute._check_goodness_of_fit_pearson(
            calibration_values=np.ones((35, 1)), locs=np.ones(1), scales=np.ones(1), skews=np.zeros(1)
        )


def test_a_failure_in_the_native_acceptance_test_propagates(monkeypatch):
    """Unlike the gamma check, the acceptance test sits outside the step's handler, so its failure propagates (#1792)."""
    # no statistic for the step: reading it raises IndexError
    monkeypatch.setattr(compute, "_native", SimpleNamespace(pearson_ks_statistics=lambda *args: np.empty(0)))
    with np.errstate(all="ignore"), pytest.raises(IndexError):
        compute._check_goodness_of_fit_pearson(
            calibration_values=np.ones((35, 1)), locs=np.ones(1), scales=np.ones(1), skews=np.zeros(1)
        )
