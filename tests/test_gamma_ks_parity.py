"""Gamma KS statistics preserve SciPy's domain and warning decisions."""

import functools
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.special
import scipy.stats

from climate_indices import compute
from climate_indices.exceptions import GoodnessOfFitWarning
from tests import conftest


def _check(values, alphas, betas):
    """Run the goodness-of-fit check as ``compute.gamma_parameters`` does."""
    compute._check_goodness_of_fit(
        compute.Distribution.gamma,
        "Gamma",
        values,
        {"alpha": alphas, "beta": betas},
        functools.partial(compute._native_gamma_ks_statistics, values, alphas, betas),
    )


@pytest.mark.parametrize("rows", [0, 1, 40, 1000])
@pytest.mark.parametrize("columns", [12, 366])
def test_statistics_match_scipy_with_missing_and_invalid_values(monkeypatch, rows, columns):
    native = conftest.import_native()
    values = np.random.default_rng(1434).gamma(2.0, 30.0, (rows, columns))
    values.reshape(-1)[::13] = np.nan
    if rows:
        values[:, 0] = np.nan
        values[0, 1:6] = [-1.0, -np.inf, np.inf, -0.0, np.nextafter(0.0, 1.0)]
    alphas = np.full(columns, 2.0)
    betas = np.full(columns, 30.0)
    alphas[6:9] = [0.0, np.inf, np.nan]
    betas[9:12] = [-1.0, np.inf, np.nan]
    # Reversed views exercise the binding's stride handling.
    values, alphas, betas = values[::-1, ::-1], alphas[::-1], betas[::-1]
    with np.errstate(all="ignore"):
        rust = native.gamma_ks_statistics(values, alphas, betas)
        monkeypatch.setattr(compute, "_native", None)
        python = compute._gamma_ks_statistics(values, alphas, betas)
    np.testing.assert_array_equal(np.isnan(rust), np.isnan(python))
    # The existing native parity contract applies to dimensionless D statistics.
    np.testing.assert_allclose(rust, python, rtol=1e-10, atol=1e-10)
    for column in range(columns):
        sample = values[:, column]
        sample = sample[~np.isnan(sample)]
        alpha, beta = alphas[column], betas[column]
        if sample.size and np.isfinite(alpha) and np.isfinite(beta) and alpha > 0 and beta > 0:
            expected = scipy.stats.kstest(sample, lambda x, a=alpha, b=beta: scipy.special.gammainc(a, x / b)).statistic
            np.testing.assert_allclose(rust[column], expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("poor", [False, True])
@pytest.mark.parametrize("columns", [12, 366])
def test_warning_text_categories_and_metadata_match(monkeypatch, poor, columns):
    native = conftest.import_native()
    quantiles = scipy.stats.gamma.ppf((np.arange(40) + 0.5) / 40, 2.0, scale=30.0)
    values = np.tile(quantiles[:, None], (1, columns))
    if poor:
        values[:] = 1000.0
    values[:, 0] = np.nan
    values[0, 1] = -1.0
    alphas, betas = np.full(columns, 2.0), np.full(columns, 30.0)
    alphas[2], betas[3] = np.inf, 0.0
    outcomes = []
    for backend in (native, None):
        recorder = conftest.NativeRecorder(backend) if backend is not None else None
        monkeypatch.setattr(compute, "_native", recorder)
        with warnings.catch_warnings(record=True) as caught, np.errstate(all="ignore"):
            warnings.simplefilter("always")
            _check(values, alphas, betas)
        if recorder is not None:
            assert "gamma_ks_statistics" in recorder.calls
        outcomes.append([(item.category, str(item.message), vars(item.message)) for item in caught])
    assert outcomes[0] == outcomes[1]
    if poor:
        assert len(outcomes[0]) == 1
        assert outcomes[0][0][0] is GoodnessOfFitWarning
        # all but the missing column and the two with unusable parameters; the negative value counts (#1989)
        assert outcomes[0][0][2]["poor_fit_count"] == columns - 3
    else:
        assert not outcomes[0]


def test_near_threshold_keeps_scipy_decision(monkeypatch):
    values = np.linspace(1.0, 100.0, 40).reshape(-1, 1)
    critical = compute._ks_critical_value(40)
    monkeypatch.setattr(
        compute, "_native", SimpleNamespace(gamma_ks_statistics=lambda *args: np.array([critical - 1e-12]))
    )
    calls = []

    def poor_fit(*, sorted_values, cdf_values):
        calls.append(None)
        return 0.01

    monkeypatch.setattr(compute, "_ks_poor_fit_p_value", poor_fit)
    with np.errstate(all="ignore"), pytest.warns(GoodnessOfFitWarning, match="step 0 \\(p=0.0100\\)"):
        _check(values, np.full(1, 2.0), np.full(1, 30.0))
    assert len(calls) == 1


def test_clearly_acceptable_statistics_skip_scipy(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("An acceptable native D must skip the SciPy check")

    monkeypatch.setattr(compute, "_native", SimpleNamespace(gamma_ks_statistics=lambda *args: np.zeros(1)))
    monkeypatch.setattr(compute, "_ks_poor_fit_p_value", fail)
    with np.errstate(all="ignore"):
        _check(np.ones((40, 1)), np.ones(1), np.ones(1))


@pytest.mark.parametrize("policy", ["warn", "raise"])
def test_special_reporting_policy_keeps_the_warning_decision(monkeypatch, policy):
    """The K-S kernel declines a reporting ``scipy.special`` policy, and the check decides as without one."""
    native = conftest.import_native()
    outcomes = []
    for backend in (native, None):
        recorder = conftest.NativeRecorder(backend) if backend is not None else None
        monkeypatch.setattr(compute, "_native", recorder)
        with (
            warnings.catch_warnings(record=True) as caught,
            np.errstate(all="ignore"),
            scipy.special.errstate(domain=policy),
        ):
            warnings.simplefilter("always")
            _check(np.full((40, 1), -1.0), np.ones(1), np.ones(1))
        if recorder is not None:
            assert "gamma_ks_statistics" not in recorder.calls
        outcomes.append([str(item.message) for item in caught if item.category is GoodnessOfFitWarning])
    assert len(outcomes[0]) == 1
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize("kind", ["float32", "masked", "numpy-policy", "old-extension", "spatial"])
def test_ineligible_inputs_keep_python(monkeypatch, kind):
    native = conftest.import_native()
    values = np.ones((40, 1))
    alphas, betas = np.ones(1), np.ones(1)
    recorder = conftest.NativeRecorder(native)
    backend = recorder
    if kind == "float32":
        values = values.astype(np.float32)
    elif kind == "masked":
        values = np.ma.array(values, mask=False)
    elif kind == "old-extension":
        backend = SimpleNamespace()
    elif kind == "spatial":
        values = values[..., None]
        alphas, betas = alphas[:, None], betas[:, None]
    monkeypatch.setattr(compute, "_native", backend)
    with np.errstate(all="warn" if kind == "numpy-policy" else "ignore"):
        # an extension without the kernel has no recorder to read below
        assert compute._native_gamma_ks_statistics(values, alphas, betas) is None
        _check(values, alphas, betas)
    assert "gamma_ks_statistics" not in recorder.calls


def test_misshaped_parameters_keep_python(monkeypatch):
    monkeypatch.setattr(compute, "_native", conftest.import_native())
    values, alphas, betas = np.ones((40, 1)), np.ones(1), np.ones(1)
    with np.errstate(all="ignore"):
        assert compute._native_gamma_ks_statistics(values, alphas, betas) is not None  # control
        assert compute._native_gamma_ks_statistics(values, alphas[:, None], betas[:, None]) is None


def test_native_failure_is_not_swallowed(monkeypatch):
    def fail(*args):
        raise RuntimeError("native failure")

    monkeypatch.setattr(compute, "_native", SimpleNamespace(gamma_ks_statistics=fail))
    with np.errstate(all="ignore"), pytest.raises(RuntimeError, match="native failure"):
        _check(np.ones((40, 1)), np.ones(1), np.ones(1))


@pytest.mark.parametrize("parameter", ["alphas", "betas"])
def test_binding_validates_shapes(parameter):
    native = conftest.import_native()
    arguments = {"values": np.ones((3, 2)), "alphas": np.ones(2), "betas": np.ones(2)}
    arguments[parameter] = np.ones(1)
    with pytest.raises(ValueError, match=parameter):
        native.gamma_ks_statistics(**arguments)
