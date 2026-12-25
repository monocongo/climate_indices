"""Behavior checks for the shared Pearson fallback and poor-fit reporting policy."""

import dataclasses
import logging
import re
import warnings
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest
import scipy.stats

from climate_indices import _distributions, compute
from climate_indices.exceptions import DistributionFittingError, GoodnessOfFitWarning
from tests import conftest


@pytest.mark.parametrize("lost_steps", [0, 6, 7])
@pytest.mark.parametrize("spatial", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    ("output_scale", "zero_handling"),
    [("normal", "classic"), ("probability", "center_of_mass"), ("bounded", "mean_zero")],
)
def test_fallback_reports_the_same_distribution_on_both_surfaces(
    lost_steps: int,
    spatial: bool,
    dtype: type[np.float32] | type[np.float64],
    output_scale: compute.OutputScale,
    zero_handling: compute.ZeroHandling,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Only newly missing values count, and exactly half does not trigger fallback."""
    values = np.random.default_rng(1418).gamma(2.0, 2.0, (40, 12)).astype(dtype)
    values[:8] = np.nan
    if spatial:
        values = np.stack([values, values], axis=-1)
    params = {
        "prob_zero": np.zeros(12, dtype=dtype),
        "loc": np.ones(12, dtype=dtype),
        "scale": np.ones(12, dtype=dtype),
        "skew": np.zeros(12, dtype=dtype),
    }
    params["scale"][:lost_steps] = 0.0
    args = (compute.Distribution.pearson, 1981, 1981, 2020, compute.Periodicity.monthly, params)
    caplog.set_level(logging.WARNING)

    with np.errstate(all="ignore"):
        result = compute.fit_and_standardize(
            values,
            *args,
            fallback_to_gamma=True,
            fallback_context="policy test",
            output_scale=output_scale,
            zero_handling=zero_handling,
        )
        with mock.patch.object(compute.FittedDistribution, "transform", side_effect=AssertionError("transform")):
            diagnostics = compute.fit_diagnostics(values, *args, fallback_to_gamma=True, fallback_context="policy test")

    fallback = lost_steps > 6
    expected_distribution = compute.Distribution.gamma if fallback else compute.Distribution.pearson
    assert diagnostics.distribution is expected_distribution
    assert diagnostics.fell_back_to_gamma is fallback
    events = [
        record.msg
        for record in caplog.records
        if isinstance(record.msg, dict) and record.msg.get("event") == "distribution_fallback"
    ]
    assert len(events) == (2 if fallback else 0)
    for event in events:
        assert event["from_distribution"] == "pearson"
        assert event["to_distribution"] == "gamma"
        assert event["context"] == "policy test"
    with np.errstate(all="ignore"):
        expected = compute.fit_and_standardize(
            values,
            expected_distribution,
            1981,
            1981,
            2020,
            compute.Periodicity.monthly,
            None if fallback else params,
            output_scale=output_scale,
            zero_handling=zero_handling,
        )
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("values", "standardized", "expected"),
    [
        ([np.nan, np.nan], [np.nan, np.nan], 0.0),
        ([1.0, np.nan, 2.0], [np.nan, np.nan, 3.0], 0.5),
        ([1.0, np.nan, 2.0], [1.0, np.nan, 3.0], 0.0),
    ],
)
def test_actual_loss_uses_only_valid_input_values(
    values: list[float], standardized: list[float], expected: float
) -> None:
    """An actual transform needs no fitted-CDF prediction or parameter broadcasting."""
    with mock.patch.object(compute, "_broadcast_parameters", side_effect=AssertionError("CDF prediction")):
        assert _distributions.pearson.lost_valid_fraction(np.array(values), {}, np.array(standardized)) == expected


@pytest.mark.parametrize("diagnostics", [False, True])
@pytest.mark.parametrize("fallback", [False, True])
def test_fit_failure_is_reported_or_propagated(
    diagnostics: bool, fallback: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """A genuine fit failure falls back only when requested, with one public event."""
    values = np.random.default_rng(1418).gamma(2.0, 2.0, (40, 12))
    surface = compute.fit_diagnostics if diagnostics else compute.fit_and_standardize
    args = (values, compute.Distribution.pearson, 1981, 1981, 2020, compute.Periodicity.monthly)
    caplog.set_level(logging.WARNING)
    failure = DistributionFittingError("Pearson fit failed", distribution_name="pearson3")
    with mock.patch.object(compute, "pearson_parameters", side_effect=failure):
        if fallback:
            result = surface(*args, fallback_to_gamma=True)
            if diagnostics:
                assert isinstance(result, compute.FitDiagnostics)
                assert result.distribution is compute.Distribution.gamma
                assert result.fell_back_to_gamma
            else:
                expected = compute.fit_and_standardize(
                    values, compute.Distribution.gamma, 1981, 1981, 2020, compute.Periodicity.monthly
                )
                np.testing.assert_array_equal(result, expected)
        else:
            with pytest.raises(DistributionFittingError) as caught:
                surface(*args)
            assert caught.value is failure
    events = [
        record.msg
        for record in caplog.records
        if isinstance(record.msg, dict) and record.msg.get("event") == "distribution_fallback"
    ]
    assert len(events) == int(fallback)
    if events:
        assert events[0]["reason"] == str(failure)


@pytest.mark.parametrize(("stage", "fallback"), [("transform", False), ("transform", True), ("loss_measurement", True)])
def test_post_fit_errors_propagate_without_fallback(fallback: bool, stage: str) -> None:
    """Only fit resolution errors can trigger Gamma fallback."""
    values = np.random.default_rng(1418).gamma(2.0, 2.0, (40, 12))
    failure = DistributionFittingError("Post-fit failure", distribution_name="pearson3")
    target = compute.FittedDistribution if stage == "transform" else _distributions.pearson
    name = "transform" if stage == "transform" else "lost_valid_fraction"
    surface = compute.fit_and_standardize if stage == "transform" else compute.fit_diagnostics
    with (
        mock.patch.object(target, name, side_effect=failure) as operation,
        mock.patch.object(compute.FittedDistribution, "resolve", wraps=compute.FittedDistribution.resolve) as resolve,
        mock.patch.object(compute._default_fallback_strategy, "log_fallback_warning") as log_fallback,
    ):
        with pytest.raises(DistributionFittingError) as caught:
            surface(
                values,
                compute.Distribution.pearson,
                1981,
                1981,
                2020,
                compute.Periodicity.monthly,
                fallback_to_gamma=fallback,
            )
        assert caught.value is failure
        operation.assert_called_once()
    resolve.assert_called_once()
    log_fallback.assert_not_called()


def test_standardization_rejects_a_missing_transform_result() -> None:
    """The transform result check must remain active when Python optimization is enabled."""
    values = np.ones((40, 12))
    with (
        mock.patch.object(compute, "_resolve_pearson_with_fallback", return_value=(None, None)),
        pytest.raises(RuntimeError, match="Pearson standardization returned no transformed values"),
    ):
        compute.fit_and_standardize(values, compute.Distribution.pearson, 1981, 1981, 2020, compute.Periodicity.monthly)


@pytest.mark.parametrize("distribution", [compute.Distribution.gamma, compute.Distribution.pearson])
@pytest.mark.parametrize("spatial", [False, True])
@pytest.mark.parametrize("steps", [1, 5, 6, 12])
def test_poor_fit_warning_aggregates_scalar_and_spatial_results(
    distribution: compute.Distribution, spatial: bool, steps: int
) -> None:
    """Each fit emits one structured warning, independent of the number of poor steps."""
    # Two separated clusters give a poor fit for both continuous distributions.
    values = np.full((60, 12), np.nan)
    values[:, :steps] = np.repeat([0.1, 100.0], 30)[:, None]
    if spatial:
        values = np.stack([values, values], axis=-1)
    fit = compute.gamma_parameters if distribution is compute.Distribution.gamma else compute.pearson_parameters
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", GoodnessOfFitWarning)
        fit(values, 1981, 1981, 2040, compute.Periodicity.monthly)
    records = [record for record in recorded if record.category is GoodnessOfFitWarning]
    assert len(records) == 1
    # a grid points at the caller's line, as a series does (#1989)
    assert records[0].filename == __file__
    warning = records[0].message
    assert isinstance(warning, GoodnessOfFitWarning)
    assert warning.distribution_name == ("gamma" if distribution is compute.Distribution.gamma else "pearson3")
    assert warning.threshold == compute.GOODNESS_OF_FIT_P_VALUE_THRESHOLD
    assert warning.poor_fit_count == steps * (2 if spatial else 1)
    assert warning.total_steps == 12 * (2 if spatial else 1)
    message = str(warning)
    named_steps = [str(step) for step in range(steps) for _ in range(2 if spatial else 1)]
    assert re.findall(r"step (\d+) \(p=", message) == named_steps[:5]
    assert ("time step/cell combinations" in message) is spatial
    if warning.poor_fit_count > 5:
        assert f", and {warning.poor_fit_count - 5} more" in message
    else:
        assert ", and " not in message


def _half_poor_steps() -> np.ndarray:
    """A 60-year monthly sample whose first six steps are two clusters and whose last six are gamma quantiles."""
    values = np.empty((60, 12))
    values[:, :6] = np.repeat([0.1, 100.0], 30)[:, None]
    values[:, 6:] = scipy.stats.gamma.ppf((np.arange(60) + 0.5) / 60, 2.0, scale=30.0)[:, None]
    return values


def _poor_fit_warnings(fit: Callable[..., object], values: np.ndarray) -> list[tuple[str, int]]:
    """The message and poor-fit count of every goodness-of-fit warning one fit emits."""
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        fit(values, 1981, 1981, 2040, compute.Periodicity.monthly)
    return [
        (str(record.message), record.message.poor_fit_count)
        for record in recorded
        if isinstance(record.message, GoodnessOfFitWarning)
    ]


@pytest.mark.parametrize("spatial", [False, True], ids=["series", "grid"])
@pytest.mark.parametrize("use_native", [False, True], ids=["python", "native"])
def test_a_gamma_step_with_a_negative_value_is_tested(
    monkeypatch: pytest.MonkeyPatch, spatial: bool, use_native: bool
) -> None:
    """The warning counts the steps that ``fit_diagnostics`` reports as poor, negative values included (#1989)."""
    monkeypatch.setattr(compute, "_native", conftest.import_native() if use_native else None)
    values = _half_poor_steps()
    values[0] = -1.0
    if spatial:
        values = np.stack([values, values], axis=-1)
    with np.errstate(all="ignore"):
        poor_fits = _poor_fit_warnings(compute.gamma_parameters, values)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            diagnostics = compute.fit_diagnostics(
                values, compute.Distribution.gamma, 1981, 1981, 2040, compute.Periodicity.monthly
            )
    expected = np.count_nonzero(diagnostics.ks_p_value < compute.GOODNESS_OF_FIT_P_VALUE_THRESHOLD)
    assert expected == (12 if spatial else 6)
    assert [count for _, count in poor_fits] == [expected]


@pytest.mark.parametrize("fit", [compute.gamma_parameters, compute.pearson_parameters])
@pytest.mark.parametrize("spatial", [False, True], ids=["series", "grid"])
def test_masked_values_stay_out_of_the_goodness_of_fit_sample(fit: Callable[..., object], spatial: bool) -> None:
    """A masked input warns as the same data with NaN does (#1989)."""
    values = _half_poor_steps()
    if spatial:
        values = np.stack([values, values], axis=-1)
    mask = np.zeros(values.shape, dtype=bool)
    mask[::3] = True
    # smaller than every sample, so a masked value that is not dropped lands inside the sorted sample
    values[mask] = 0.001
    masked = _poor_fit_warnings(fit, np.ma.array(values, mask=mask))
    assert masked == _poor_fit_warnings(fit, np.where(mask, np.nan, values))
    assert [count for _, count in masked] == [12 if spatial else 6]


@pytest.mark.parametrize("fit", [compute.gamma_parameters, compute.pearson_parameters])
@pytest.mark.parametrize("spatial", [False, True], ids=["series", "grid"])
@pytest.mark.parametrize("old_extension", [False, True], ids=["no-extension", "old-extension"])
def test_a_cdf_failure_in_the_goodness_of_fit_check_does_not_stop_the_fit(
    monkeypatch: pytest.MonkeyPatch, fit: Callable[..., tuple[np.ndarray, ...]], spatial: bool, old_extension: bool
) -> None:
    """The check only warns, so a SciPy CDF that raises costs the warning and never the fit (#1989).

    An extension that predates the family's CDF kernel leaves the CDF to SciPy too.
    """
    monkeypatch.setattr(compute, "_native", SimpleNamespace() if old_extension else None)
    values = _half_poor_steps()
    if spatial:
        values = np.stack([values, values], axis=-1)
    args = (values, 1981, 1981, 2040, compute.Periodicity.monthly)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GoodnessOfFitWarning)
        expected = fit(*args)

    def fail(*_args: object) -> None:
        raise ValueError("CDF failure")

    for distribution in (compute.Distribution.gamma, compute.Distribution.pearson):
        entry = dataclasses.replace(_distributions.FAMILIES[distribution], cdf=fail)
        monkeypatch.setitem(_distributions.FAMILIES, distribution, entry)
    # the policy under which the extension takes a call
    with conftest.native_errstate():
        np.testing.assert_equal(fit(*args), expected)


@pytest.mark.parametrize("fit", [compute.gamma_parameters, compute.pearson_parameters])
@pytest.mark.parametrize("spatial", [False, True], ids=["series", "grid"])
def test_a_cdf_failure_on_the_whole_block_leaves_the_exact_tests(
    monkeypatch: pytest.MonkeyPatch, fit: Callable[..., object], spatial: bool
) -> None:
    """Without the first pass every series gets the exact test, so the warning is the same (#1989)."""
    values = _half_poor_steps()
    if spatial:
        values = np.stack([values, values], axis=-1)
    expected = _poor_fit_warnings(fit, values)
    assert [count for _, count in expected] == [12 if spatial else 6]
    for distribution in (compute.Distribution.gamma, compute.Distribution.pearson):
        entry = _distributions.FAMILIES[distribution]

        def cdf(sample: np.ndarray, parameters: Mapping[str, Any], original: Any = entry.cdf) -> np.ndarray:
            if sample.ndim > 1:
                raise ValueError("CDF failure")
            result: np.ndarray = original(sample, parameters)
            return result

        monkeypatch.setitem(_distributions.FAMILIES, distribution, dataclasses.replace(entry, cdf=cdf))
    assert _poor_fit_warnings(fit, values) == expected


@pytest.mark.parametrize("distribution", [compute.Distribution.gamma, compute.Distribution.pearson])
@pytest.mark.parametrize("spatial", [False, True], ids=["series", "grid"])
def test_series_with_different_sample_sizes_are_judged_as_fit_diagnostics_judges_them(
    distribution: compute.Distribution, spatial: bool
) -> None:
    """Each series of a block has the critical D value of its own sample size (#1989)."""
    rng = np.random.default_rng(1989)
    shape = (60, 12, 20) if spatial else (60, 12)
    clusters = np.where(rng.random(shape) < 0.5, 1.0, 1000.0)
    # the later a step, the larger its share of a second cluster and the smaller its sample
    steps = np.arange(12).reshape((-1,) + (1,) * (len(shape) - 2))
    values = np.where(rng.random(shape) < steps / 24, clusters, rng.gamma(2.0, 30.0, shape))
    values[rng.random(shape) < steps / 16] = np.nan
    args = (1981, 1981, 2040, compute.Periodicity.monthly)
    fit = compute.gamma_parameters if distribution is compute.Distribution.gamma else compute.pearson_parameters
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        diagnostics = compute.fit_diagnostics(values, distribution, *args)
    expected = np.count_nonzero(diagnostics.ks_p_value < compute.GOODNESS_OF_FIT_P_VALUE_THRESHOLD)
    assert 0 < expected < diagnostics.n_valid.size
    assert [count for _, count in _poor_fit_warnings(fit, values)] == [expected]


@pytest.mark.parametrize("fit", [compute.gamma_parameters, compute.pearson_parameters])
@pytest.mark.parametrize("spatial", [False, True], ids=["series", "grid"])
def test_a_failed_exact_test_does_not_stop_the_fit(
    monkeypatch: pytest.MonkeyPatch, fit: Callable[..., object], spatial: bool
) -> None:
    """An exact p-value that SciPy cannot compute costs the warning, as a CDF does (#1989)."""
    values = _half_poor_steps()
    if spatial:
        values = np.stack([values, values], axis=-1)
    exact_p_value = mock.Mock(side_effect=ValueError("p-value failure"))
    monkeypatch.setattr(compute, "_ks_exact_p_value", exact_p_value)
    assert not _poor_fit_warnings(fit, values)
    assert exact_p_value.call_count == (12 if spatial else 6)


@pytest.mark.parametrize(("masked", "expected"), [(False, np.float32), (True, np.float64)], ids=["plain", "masked"])
def test_only_a_masked_float32_sample_is_tested_at_float64(masked: bool, expected: type[np.floating]) -> None:
    """The sample's dtype sets the epsilon of both steps, and a mask fills at float64 as in ``fit_diagnostics``."""
    values = np.ones((3, 1), dtype=np.float32)
    sorted_values, _ = compute._ks_sample(np.ma.array(values, mask=False) if masked else values)
    assert sorted_values.dtype == expected


@pytest.mark.parametrize("fit", [compute.gamma_parameters, compute.pearson_parameters])
@pytest.mark.parametrize("spatial", [False, True], ids=["series", "grid"])
def test_a_block_evaluates_its_cdf_once(
    monkeypatch: pytest.MonkeyPatch, fit: Callable[..., object], spatial: bool
) -> None:
    """The exact tests of the poor fits reuse the CDF of the first pass, which is evaluated at float64 (#1989)."""
    monkeypatch.setattr(compute, "_native", None)
    values = _half_poor_steps().astype(np.float32)
    if spatial:
        values = np.stack([values, values], axis=-1)
    samples = []
    for distribution in (compute.Distribution.gamma, compute.Distribution.pearson):
        entry = _distributions.FAMILIES[distribution]

        def cdf(sample: np.ndarray, parameters: Mapping[str, Any], original: Any = entry.cdf) -> np.ndarray:
            samples.append((sample.shape, sample.dtype))
            result: np.ndarray = original(sample, parameters)
            return result

        monkeypatch.setitem(_distributions.FAMILIES, distribution, dataclasses.replace(entry, cdf=cdf))
    assert [count for _, count in _poor_fit_warnings(fit, values)] == [12 if spatial else 6]
    assert samples == [(values.shape, np.float64)]


@pytest.mark.parametrize("spatial", [False, True], ids=["series", "grid"])
@pytest.mark.parametrize(
    ("distribution", "parameters", "kernels"),
    [
        (compute.Distribution.gamma, {"alpha": 2.0, "beta": 30.0}, ("gamma_ks_statistics", "gamma_probabilities")),
        (
            compute.Distribution.pearson,
            {"loc": 60.0, "scale": 30.0, "skew": 0.0},
            ("pearson_ks_statistics", "pearson_cdf"),
        ),
    ],
)
def test_an_error_of_the_native_cdf_propagates(
    monkeypatch: pytest.MonkeyPatch,
    distribution: compute.Distribution,
    parameters: dict[str, float],
    kernels: tuple[str, str],
    spatial: bool,
) -> None:
    """An extension error is never hidden or retried in Python (ADR-0017), here as in the transforms (#1989)."""

    def fail(*_args: object) -> None:
        raise RuntimeError("native failure")

    shape = (12, 2) if spatial else (12,)
    # the K-S kernel reports a poor fit, so a series reaches the exact test and its CDF
    extension = SimpleNamespace(**{kernels[0]: lambda *_args: np.ones(12), kernels[1]: fail})
    monkeypatch.setattr(compute, "_native", extension)
    values = np.full((40, *shape), 1000.0)
    fitted = {key: np.full(shape, value) for key, value in parameters.items()}
    statistics = None if spatial else np.ones(12)
    with conftest.native_errstate(), pytest.raises(RuntimeError, match="native failure"):
        compute._check_goodness_of_fit(distribution, "Family", values, fitted, lambda: statistics)


@pytest.mark.parametrize("fit", [compute.gamma_parameters, compute.pearson_parameters])
def test_a_reporting_numpy_policy_does_not_stop_the_check_of_a_long_series(fit: Callable[..., object]) -> None:
    """The critical D value of a long sample underflows inside SciPy, which is no error of the caller's data (#1989)."""
    values = np.random.default_rng(1989).gamma(2.0, 30.0, (800, 12))
    compute._ks_critical_value.cache_clear()
    with np.errstate(all="raise"):
        fit(values, 1001, 1001, 1800, compute.Periodicity.monthly)


@pytest.mark.parametrize("fit", [compute.gamma_parameters, compute.pearson_parameters])
@pytest.mark.parametrize("spatial", [False, True], ids=["series", "grid"])
def test_a_longdouble_input_warns_as_float64_does(fit: Callable[..., object], spatial: bool) -> None:
    """SciPy rejects a 128-bit sample, so the check tests it as float64 (#1989)."""
    values = _half_poor_steps().astype(np.longdouble)
    if spatial:
        values = np.stack([values, values], axis=-1)
    counts = [count for _, count in _poor_fit_warnings(fit, values)]
    assert counts == [12 if spatial else 6]


@pytest.mark.skipif(np.finfo(np.longdouble).max == np.finfo(float).max, reason="long double is float64 here")
@pytest.mark.parametrize("spatial", [False, True], ids=["series", "grid"])
def test_a_longdouble_fit_outside_the_float64_range_does_not_stop_in_the_check(spatial: bool) -> None:
    """The check casts the sample and the fitted parameters, and neither cast stops the fit (#1989)."""
    values = _half_poor_steps().astype(np.longdouble)
    values[0, 0] = np.longdouble("1e4000")
    if spatial:
        values = np.stack([values, values], axis=-1)
    with np.errstate(over="raise", under="raise"):
        _, betas = compute.gamma_parameters(values, 1981, 1981, 2040, compute.Periodicity.monthly)
    assert np.all(betas[0] > np.finfo(float).max)


@pytest.mark.skipif(np.finfo(np.longdouble).max == np.finfo(float).max, reason="long double is float64 here")
def test_a_longdouble_scale_outside_the_float64_range_is_unusable_on_both_surfaces() -> None:
    """A fit whose values fit in float64 and whose scale does not is judged by neither surface (#1989)."""
    values = np.repeat(np.array([1.0, 1.7e308]), 30)[:, None].repeat(12, axis=1).astype(np.longdouble)
    args = (1981, 1981, 2040, compute.Periodicity.monthly)
    with np.errstate(over="raise", under="raise"):
        assert not _poor_fit_warnings(compute.gamma_parameters, values)
        diagnostics = compute.fit_diagnostics(values, compute.Distribution.gamma, *args)
    # the reported parameter keeps the dtype of the fit
    assert np.all(diagnostics.parameters["beta"] > np.finfo(float).max)
    assert np.all(np.isnan(diagnostics.ks_p_value))


@pytest.mark.skipif(np.finfo(np.longdouble).max == np.finfo(float).max, reason="long double is float64 here")
@pytest.mark.parametrize("masked", [False, True])
def test_a_longdouble_value_outside_the_float64_range_stays_in_the_sample(masked: bool) -> None:
    """The cast to float64 neither drops a value the fit used nor raises under the caller's policy (#1989)."""
    values = np.array([[np.longdouble("1e-4000")], [np.longdouble(1.0)], [np.longdouble("1e4000")]])
    if masked:
        values = np.ma.array(values, mask=np.zeros(values.shape, dtype=bool))
    with np.errstate(all="raise"):
        sorted_values, counts = compute._ks_sample(values)
    np.testing.assert_array_equal(counts, [3])
    np.testing.assert_array_equal(sorted_values, [[0.0], [1.0], [np.inf]])
    assert sorted_values.dtype == np.float64


def test_series_without_a_usable_fit_raise_no_floating_point_warning() -> None:
    """The check evaluates every series at once, and one without a sample or a fit must stay silent (#1989)."""
    values = _half_poor_steps()
    values[:, 0] = np.nan
    parameters = {"loc": np.full(12, 60.0), "scale": np.full(12, 30.0), "skew": np.zeros(12)}
    parameters["scale"][1] = 0.0
    # recorded, not raised: the check would swallow an error that the CDF raises
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        compute._check_goodness_of_fit(
            compute.Distribution.pearson, "Pearson Type III", values, parameters, lambda: None
        )
    assert [record.category for record in recorded] == [GoodnessOfFitWarning]


@pytest.mark.parametrize(
    ("fit", "kernel"),
    [
        (compute.gamma_parameters, "_native_gamma_ks_statistics"),
        (compute.pearson_parameters, "_native_pearson_ks_statistics"),
    ],
)
def test_a_malformed_native_statistic_raises(
    monkeypatch: pytest.MonkeyPatch, fit: Callable[..., object], kernel: str
) -> None:
    """A native result without one statistic per step is an extension fault, so neither family hides it (#1989)."""
    monkeypatch.setattr(compute, kernel, lambda *_args: np.ones(1))
    values = _half_poor_steps()
    with pytest.raises(ValueError, match="reshape"):
        fit(values, 1981, 1981, 2040, compute.Periodicity.monthly)


def test_the_goodness_of_fit_check_rejects_a_family_without_a_usability_test() -> None:
    """A family that the check cannot judge is a programming error, not a fit without a warning (#1989)."""
    with pytest.raises(ValueError, match="Unsupported distribution for goodness-of-fit"):
        compute._check_goodness_of_fit(compute.Distribution.beta, "Beta", np.ones((40, 12)), {}, lambda: None)


@pytest.mark.parametrize("shape", [(0, 12), (0, 12, 2)], ids=["series", "grid"])
def test_the_goodness_of_fit_check_accepts_a_record_without_years(shape: tuple[int, ...]) -> None:
    """There is nothing to test, so nothing is reported and nothing raises (#1989)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", GoodnessOfFitWarning)
        parameters = compute.pearson_parameters(np.empty(shape), 1981, 1981, 2020, compute.Periodicity.monthly)
    for parameter in parameters:
        np.testing.assert_array_equal(parameter, np.zeros(shape[1:]))
