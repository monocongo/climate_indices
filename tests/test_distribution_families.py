"""Tests for the private distribution family table (#1832)."""

import dataclasses
import logging
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.special
import scipy.stats

from climate_indices import _distributions, _native_backend, compute, suitability
from climate_indices._distributions import _mixture, _scale
from climate_indices._distributions import beta as beta_family
from climate_indices._distributions import empirical as empirical_family
from climate_indices._distributions import gamma as gamma_family
from climate_indices._distributions import gev as gev_family
from climate_indices._distributions import loglogistic as loglogistic_family
from climate_indices._distributions import normal as normal_family
from climate_indices._distributions import pearson as pearson_family
from climate_indices._distributions import t_location_scale as t_family
from climate_indices.exceptions import GoodnessOfFitWarning, InvalidArgumentError
from climate_indices.vocabulary import Distribution
from tests import conftest

_SPAI_ONLY = (Distribution.normal, Distribution.t_location_scale)

#: The members whose entry builds a fit: every table entry but SPAI's normal and t, which hold only their math.
_BUILDING_FAMILIES = [member for member, entry in _distributions.FAMILIES.items() if entry.builds_fit]


@pytest.mark.parametrize("member", _SPAI_ONLY)
def test_a_family_that_builds_no_fit_cannot_build_one(member: Distribution) -> None:
    """A SPAI-only member has a table entry now, but none of the three pieces a fit needs, so it cannot build one.

    It used to fall through to the log-logistic transform instead of failing.
    """
    parameters = {"loc": np.zeros(12), "scale": np.ones(12), "shape": np.zeros(12)}

    with pytest.raises(ValueError, match="Unsupported distribution"):
        compute.FittedDistribution(member, parameters, compute.Periodicity.monthly)


def test_parameter_keys_keep_their_canonical_order() -> None:
    """``suitability``'s xarray output order and the Pearson unpacking follow this order, so it is pinned."""
    assert compute._PARAMETER_KEYS == {
        "gamma": ("alpha", "beta", "prob_zero"),
        "pearson": ("prob_zero", "loc", "scale", "skew"),
        "loglogistic": ("loc", "scale", "shape"),
        "gev": ("loc", "scale", "shape"),
        "beta": ("alpha", "beta", "prob_zero", "prob_one"),
    }


@pytest.mark.parametrize("malformed", ["gamma", object(), [], Distribution.normal, Distribution.t_location_scale])
def test_the_table_rejects_a_malformed_or_unlisted_distribution(malformed: object) -> None:
    """A string, an unhashable value and a member that builds no fit all get the documented ValueError."""
    with pytest.raises(ValueError, match="Unsupported distribution"):
        _distributions.family(malformed)


_PROBABILITIES = np.array([0.0, 1e-9, 0.02, 0.3, 0.5, 0.97, 1.0 - 1e-9, 1.0, np.nan])


class _FakeNative:
    """A stand-in for the extension that records its ``norm_ppf`` calls."""

    def __init__(self) -> None:
        self.calls = 0

    def norm_ppf(self, probabilities: np.ndarray) -> np.ndarray:
        self.calls += 1
        return scipy.stats.norm.ppf(probabilities)


@pytest.mark.parametrize("inverse_normal", ["native", "ndtri"])
def test_the_output_scales_agree_with_their_definitions(inverse_normal: _scale.InverseNormal) -> None:
    """Probability returns the input, bounded is 2p - 1, and normal is the normal quantile (bit for bit)."""
    probabilities = _PROBABILITIES.copy()
    assert _scale.to_output_scale(probabilities, "probability", inverse_normal=inverse_normal) is probabilities

    bounded = _scale.to_output_scale(_PROBABILITIES.copy(), "bounded", inverse_normal=inverse_normal)
    np.testing.assert_array_equal(bounded, (2.0 * _PROBABILITIES) - 1.0)

    normal = _scale.to_output_scale(_PROBABILITIES.copy(), "normal", inverse_normal=inverse_normal)
    np.testing.assert_array_equal(normal, scipy.stats.norm.ppf(_PROBABILITIES))


@pytest.mark.parametrize("output_scale", ["normal", "bounded"])
def test_the_ndtri_flag_works_in_place(output_scale: compute.OutputScale) -> None:
    """The empirical transform keeps its one input-sized allocation, so it writes into the caller's array."""
    probabilities = _PROBABILITIES.copy()

    assert _scale.to_output_scale(probabilities, output_scale, inverse_normal="ndtri") is probabilities
    assert not np.array_equal(probabilities, _PROBABILITIES, equal_nan=True)


def test_other_scales_leave_the_input_alone() -> None:
    probabilities = _PROBABILITIES.copy()

    _scale.to_output_scale(probabilities, "bounded", inverse_normal="native")
    _scale.to_output_scale(probabilities, "normal", inverse_normal="native")

    np.testing.assert_array_equal(probabilities, _PROBABILITIES)


def test_bounded_keeps_the_input_dtype() -> None:
    float32 = _PROBABILITIES.astype(np.float32)

    assert _scale.to_output_scale(float32, "bounded", inverse_normal="native").dtype == np.float32


@pytest.mark.parametrize(
    ("allowed", "switch", "calls"),
    [(True, _FakeNative(), 1), (False, _FakeNative(), 0), (True, None, 0)],
    ids=["allowed", "policy_declines", "switched_off"],
)
def test_the_native_flag_needs_the_switch_and_the_floating_point_policy(
    monkeypatch: pytest.MonkeyPatch, allowed: bool, switch: _FakeNative | None, calls: int
) -> None:
    monkeypatch.setattr(_native_backend, "policy_allows", lambda: allowed)

    result = _scale.to_output_scale(_PROBABILITIES.copy(), "normal", inverse_normal="native", native=switch)

    assert (switch.calls if switch else 0) == calls
    np.testing.assert_array_equal(result, scipy.stats.norm.ppf(_PROBABILITIES))


def test_a_failed_inverse_normal_becomes_the_familys_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_probabilities: np.ndarray) -> np.ndarray:
        raise FloatingPointError("overflow")

    monkeypatch.setattr(scipy.stats.norm, "ppf", fail)

    probabilities = _PROBABILITIES.copy()
    with pytest.raises(FloatingPointError, match="overflow"):
        _scale.to_output_scale(probabilities, "normal", inverse_normal="native")
    probabilities = _PROBABILITIES.copy()
    with pytest.raises(KeyError, match="family error") as caught:
        _scale.to_output_scale(
            probabilities,
            "normal",
            inverse_normal="native",
            on_error=lambda error: KeyError("family error"),
        )
    assert isinstance(caught.value.__cause__, FloatingPointError)
    # a scale that needs no inverse normal cannot fail in it
    np.testing.assert_array_equal(
        _scale.to_output_scale(_PROBABILITIES.copy(), "probability", inverse_normal="native", on_error=None),
        _PROBABILITIES,
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_mix_is_the_expression_every_family_has_always_used(dtype: type[np.floating]) -> None:
    """The mixture keeps its operation order and the caller's dtype, so every family stays bit-identical."""
    rng = np.random.default_rng(1832)
    p0 = rng.uniform(0.0, 0.6, (3, 12)).astype(dtype)
    p1 = rng.uniform(0.0, 0.3, (3, 12)).astype(dtype)
    cdf = rng.uniform(0.0, 1.0, (3, 12)).astype(dtype)

    lower = _mixture.mix(p0, cdf)
    both = _mixture.mix(p0, cdf, p1)

    np.testing.assert_array_equal(lower, p0 + ((1 - p0) * cdf))
    np.testing.assert_array_equal(both, p0 + (1.0 - p0 - p1) * cdf)
    assert lower.dtype == both.dtype == dtype
    # a beta fit with no upper mass is the gamma expression
    np.testing.assert_array_equal(_mixture.mix(p0, cdf, 0.0), lower)


def test_a_classic_zero_needs_no_placement() -> None:
    scores = np.array([-1.0, 0.0, 2.0])

    assert _mixture.place_zeros(scores, scores == 0.0, np.full(3, 0.4), "classic") is scores


def test_the_table_can_be_imported_before_compute() -> None:
    """``compute`` reads ``FAMILIES`` while it is imported, so ``_distributions`` must define it first.

    The package's own ``__init__`` imports ``compute`` before anything here, so the order is exercised in a
    fresh interpreter whose ``climate_indices`` package has not run its ``__init__``.
    """
    package = Path(_distributions.__file__).parent.parent
    code = (
        "import sys, types\n"
        "package = types.ModuleType('climate_indices')\n"
        f"package.__path__ = [{str(package)!r}]\n"
        "sys.modules['climate_indices'] = package\n"
        "import climate_indices._distributions as families\n"
        "from climate_indices import compute\n"
        "assert compute._PARAMETER_KEYS['pearson'] == families.FAMILIES[compute.Distribution.pearson].keys\n"
    )

    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)

    assert done.returncode == 0, done.stderr


def test_an_empirical_fit_hands_its_pool_window_and_scale_to_the_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only an hourly fit sets these, so the daily and monthly recordings of the identity script never reach them."""
    seen: dict[str, object] = {}

    def kernel(values: np.ndarray, sample: np.ndarray, output_scale: str, **keywords: int) -> np.ndarray:
        seen.update(output_scale=output_scale, **keywords)
        return values

    monkeypatch.setattr(empirical_family, "rank", kernel)
    fitted = types.SimpleNamespace(pool_window_days=5, scale=3)
    values, sample = np.arange(4.0), np.arange(8.0)

    empirical = _distributions.family(Distribution.empirical)

    result = empirical.transform(fitted, values, {}, sample, "bounded", "classic")

    assert result is values
    assert seen == {"output_scale": "bounded", "pool_window_days": 5, "scale": 3}
    with pytest.raises(ValueError, match="requires a Calibration Period sample"):
        empirical.transform(fitted, values, {}, None, "normal", "classic")


@pytest.mark.parametrize("use_native", [False, True], ids=["python", "native"])
def test_gamma_cdf_matches_scipy_including_negatives_and_invalid_parameters(
    monkeypatch: pytest.MonkeyPatch, use_native: bool
) -> None:
    """Gamma's continuous CDF returns 0 for x < 0, NaN for invalid parameters, and matches SciPy on both backends."""
    recorder = conftest.NativeRecorder(conftest.import_native()) if use_native else None
    monkeypatch.setattr(compute, "_native", recorder)
    sample = np.array([-5.0, -0.0, 0.0, 0.5, 10.0, 120.0, np.nan])
    sample.setflags(write=False)
    params_scalar = {"alpha": 2.5, "beta": 20.0}
    expected = scipy.stats.gamma.cdf(sample, a=2.5, scale=20.0)

    with np.errstate(over="warn"):
        np.testing.assert_array_equal(gamma_family.cdf(sample, params_scalar), expected)
    if recorder is not None:
        assert not recorder.calls

    with np.errstate(all="ignore"):
        got_1d = gamma_family.cdf(sample, params_scalar)
        np.testing.assert_allclose(got_1d, expected, rtol=1e-10, atol=1e-10, equal_nan=True)
        assert got_1d[0] == 0.0
        if recorder is not None:
            assert recorder.calls == {"gamma_probabilities"}
            recorder.calls.clear()

        block = np.column_stack([sample, sample * 2.0])
        params_2d = {"alpha": np.array([2.5, -1.0]), "beta": np.array([20.0, 20.0])}
        got_2d = gamma_family.cdf(block, params_2d)
        expected_2d = scipy.stats.gamma.cdf(block, a=params_2d["alpha"], scale=params_2d["beta"])
        np.testing.assert_allclose(got_2d, expected_2d, rtol=1e-10, atol=1e-10, equal_nan=True)
        # Invalid column must stay NaN even at x == 0.0 (not 0.0 from gamma_probabilities's zero shortcut).
        assert np.isnan(got_2d[:, 1]).all()
        if recorder is not None:
            assert recorder.calls == {"gamma_probabilities"}

        # Invalid scalar parameters also return all-NaN (including at x == 0.0).
        assert np.isnan(gamma_family.cdf(sample, {"alpha": np.nan, "beta": 20.0})).all()


def test_gamma_usable_requires_finite_prob_zero_in_fit_diagnostics() -> None:
    """``isfinite(prob_zero)`` joins gamma's ``usable`` predicate (#1832), so NaN p0 marks diagnostics unusable."""
    params = {
        "alpha": np.array([2.0, 2.0, -1.0, np.nan]),
        "beta": np.array([10.0, 10.0, 10.0, 10.0]),
        "prob_zero": np.array([0.1, np.nan, 0.1, 0.1]),
    }
    np.testing.assert_array_equal(gamma_family.usable(params), [True, False, False, False])

    rng = np.random.default_rng(1832)
    values = rng.gamma(2.0, 15.0, (20, 12))
    prob_zero = np.zeros(12)
    prob_zero[3] = np.nan
    diagnostics = compute.fit_diagnostics(
        values,
        Distribution.gamma,
        2000,
        2000,
        2019,
        compute.Periodicity.monthly,
        fitting_params={"alpha": np.full(12, 2.0), "beta": np.full(12, 15.0), "prob_zero": prob_zero},
    )
    assert np.isnan(diagnostics.ks_statistic[3])
    assert np.isnan(diagnostics.ks_p_value[3])
    assert np.isfinite(diagnostics.ks_statistic[0])


def test_gamma_fit_diagnostics_scores_negative_values_at_zero_cdf() -> None:
    """Replacing ``gammainc`` with gamma's CDF moves K-S diagnostics at x < 0 from NaN to finite (#1832)."""
    sample = np.concatenate((np.linspace(-100.0, -80.0, 12), np.linspace(10.0, 30.0, 8)))
    values = np.tile(sample[:, None], (1, 12))
    diagnostics = compute.fit_diagnostics(
        values,
        Distribution.gamma,
        2000,
        2000,
        2019,
        compute.Periodicity.monthly,
        fitting_params={"alpha": np.full(12, 2.0), "beta": np.full(12, 10.0), "prob_zero": np.zeros(12)},
    )
    expected = scipy.stats.kstest(sample, scipy.stats.gamma(a=2.0, scale=10.0).cdf)
    np.testing.assert_allclose(diagnostics.ks_statistic, expected.statistic)
    np.testing.assert_allclose(diagnostics.ks_p_value, expected.pvalue)


def test_gamma_fit_diagnostics_honors_numpy_overflow_policy() -> None:
    fitted = compute.FittedDistribution(
        Distribution.gamma, {"alpha": np.ones(12), "beta": np.full(12, 1e-309)}, compute.Periodicity.monthly
    )
    values = np.full((2, 12), 2.0)
    with np.errstate(over="raise"), pytest.raises(FloatingPointError, match="overflow encountered in divide"):
        fitted.diagnostics(values)


def test_gamma_ppf_logpdf_and_zero_mass_match_definitions() -> None:
    params = {"alpha": np.array([2.5]), "beta": np.array([20.0]), "prob_zero": np.array([0.15])}
    u = np.linspace(0.05, 0.95, 19)
    q = gamma_family.ppf(u, {"alpha": 2.5, "beta": 20.0})
    np.testing.assert_allclose(gamma_family.cdf(q, {"alpha": 2.5, "beta": 20.0}), u, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        gamma_family.logpdf(q, {"alpha": 2.5, "beta": 20.0}),
        scipy.stats.gamma.logpdf(q, a=2.5, scale=20.0),
        rtol=1e-14,
        atol=1e-14,
    )
    zm = gamma_family.zero_mass(params)
    np.testing.assert_array_equal(zm, params["prob_zero"])
    assert zm is not params["prob_zero"]


def test_gamma_module_can_be_imported_before_compute() -> None:
    """Importing ``_distributions.gamma`` in a fresh interpreter must not trigger an import cycle."""
    package = Path(_distributions.__file__).parent.parent
    code = (
        "import sys, types\n"
        "package = types.ModuleType('climate_indices')\n"
        f"package.__path__ = [{str(package)!r}]\n"
        "sys.modules['climate_indices'] = package\n"
        "import climate_indices._distributions.gamma as gamma\n"
        "from climate_indices import compute\n"
        "assert compute._distributions.FAMILIES[compute.Distribution.gamma].transform is gamma.transform\n"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    ("alpha", "beta"),
    [(np.inf, 1.0), (1.0, np.inf)],
    ids=["inf-alpha", "inf-beta"],
)
def test_gamma_cdf_preserves_native_scipy_parity_at_positive_infinity(
    monkeypatch: pytest.MonkeyPatch, alpha: float, beta: float
) -> None:
    """Rust ``gamma_cdf`` matches SciPy at ``+inf`` parameters on both 1-D scalar and 2-D column paths."""
    recorder = conftest.NativeRecorder(conftest.import_native())
    monkeypatch.setattr(compute, "_native", recorder)
    sample = np.array([-1.0, 0.0, 1.0, np.inf, -np.inf, np.nan])
    with np.errstate(all="ignore"):
        expected = scipy.stats.gamma.cdf(sample, a=alpha, scale=beta)
        got_1d = gamma_family.cdf(sample, {"alpha": alpha, "beta": beta})
        np.testing.assert_array_equal(got_1d, expected)
        assert recorder.calls == {"gamma_probabilities"}
        recorder.calls.clear()

        block = np.column_stack([sample, sample])
        got_2d = gamma_family.cdf(block, {"alpha": np.array([alpha, -1.0]), "beta": np.array([beta, 1.0])})
        np.testing.assert_array_equal(got_2d[:, 0], expected)
        assert np.isnan(got_2d[:, 1]).all()
        assert recorder.calls == {"gamma_probabilities"}


def test_fit_diagnostics_preserves_prob_zero_fallback_for_non_pearson_families() -> None:
    """Constructing ``FitDiagnostics`` for a family without a ``zero_mass`` callback copies ``prob_zero``."""
    p0 = np.full(12, 0.2)
    diag = compute.FitDiagnostics(
        distribution=Distribution.beta,
        parameters={"alpha": np.ones(12), "beta": np.ones(12), "prob_zero": p0, "prob_one": np.zeros(12)},
        prob_zero=p0,
        n_valid=np.full(12, 10),
        ks_statistic=np.full(12, np.nan),
        ks_p_value=np.full(12, np.nan),
        fell_back_to_gamma=False,
    )
    assert diag.zero_mass is not None
    np.testing.assert_array_equal(diag.zero_mass, p0)
    assert diag.zero_mass is not p0


def test_hand_constructed_gamma_fit_without_prob_zero_can_run_diagnostics() -> None:
    """Omitting ``prob_zero`` on a direct ``FittedDistribution`` still evaluates gamma diagnostics cleanly."""
    rng = np.random.default_rng(1832)
    values = rng.gamma(2.0, 15.0, (20, 12))
    fitted = compute.FittedDistribution(
        Distribution.gamma, {"alpha": np.full(12, 2.0), "beta": np.full(12, 15.0)}, compute.Periodicity.monthly
    )
    ks, p_val, n_valid, _ = fitted.diagnostics(values)
    assert np.isfinite(ks).all()
    assert np.isfinite(p_val).all()
    assert (n_valid == 20).all()


_PEARSON = {"skew": 1.2, "loc": 30.0, "scale": 25.0}


@pytest.mark.parametrize("use_native", [False, True], ids=["python", "native"])
def test_pearson_cdf_matches_scipy_and_reaches_the_kernel_only_under_the_ignore_policy(
    monkeypatch: pytest.MonkeyPatch, use_native: bool
) -> None:
    """One series and a block match SciPy on both backends, and the kernel is recorded for each layout."""
    recorder = conftest.NativeRecorder(conftest.import_native()) if use_native else None
    monkeypatch.setattr(compute, "_native", recorder)
    sample = np.array([-5.0, 0.0, 0.5, 10.0, 120.0, np.nan])
    sample.setflags(write=False)
    expected = scipy.stats.pearson3.cdf(sample, 1.2, loc=30.0, scale=25.0)

    # the default policy keeps the caller's reporting, so the kernel declines and SciPy answers bit for bit.
    # The NaN contract is independent of that call, so the non-native CI leg pins a value too.
    python_result = pearson_family.cdf(sample, _PEARSON)
    np.testing.assert_array_equal(python_result, expected)
    assert np.isnan(python_result[-1])
    if recorder is not None:
        assert not recorder.calls

    with np.errstate(all="ignore"):
        native_result = pearson_family.cdf(sample, _PEARSON)
        np.testing.assert_allclose(native_result, expected, rtol=1e-10, atol=1e-10)
        assert np.isnan(native_result[-1])
        if recorder is not None:
            assert recorder.calls == {"pearson_cdf"}
            recorder.calls.clear()

        block = np.column_stack([sample, sample * 2.0])
        block_parameters = {"skew": np.array([1.2, -0.7]), "loc": np.array([30.0, 5.0]), "scale": np.array([25.0, 4.0])}
        expected_block = scipy.stats.pearson3.cdf(
            block, block_parameters["skew"], loc=block_parameters["loc"], scale=block_parameters["scale"]
        )
        np.testing.assert_allclose(pearson_family.cdf(block, block_parameters), expected_block, rtol=1e-10, atol=1e-10)
        if recorder is not None:
            assert recorder.calls == {"pearson_cdf"}


def test_pearson_cdf_runs_under_the_callers_numpy_error_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CDF does not wrap SciPy in its own ``np.errstate``, so ``over="raise"`` reaches it (as for gamma)."""
    monkeypatch.setattr(compute, "_native", None)
    seen: dict[str, str] = {}

    def spy(values: np.ndarray, *_arguments: object, **_keywords: object) -> np.ndarray:
        seen.update(np.geterr())
        return np.zeros_like(values)

    monkeypatch.setattr(scipy.stats.pearson3, "cdf", spy)

    with np.errstate(over="raise", invalid="raise"):
        pearson_family.cdf(np.arange(3.0), _PEARSON)

    assert seen["over"] == seen["invalid"] == "raise"


def test_pearson_cdf_skips_the_kernel_gate_outside_the_ignore_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Diagnostics call the CDF once per series, so the default policy goes straight to SciPy (measured: a few percent)."""
    gate_calls: list[int] = []

    def gate(values: np.ndarray, *_arguments: object) -> None:
        gate_calls.append(values.ndim)

    monkeypatch.setattr(pearson_family, "_native_cdf", gate)
    series = np.arange(3.0)

    pearson_family.cdf(series, _PEARSON)
    assert not gate_calls

    with np.errstate(all="ignore"):  # the control: the same call does reach the gate when the policy allows it
        pearson_family.cdf(series, _PEARSON)
    assert gate_calls


@pytest.mark.parametrize("skew", [1e200, -1e200])
def test_a_pearson_skew_the_cdf_cannot_score_is_not_usable(skew: float) -> None:
    """The gamma shape ``4 / skew**2`` underflows to zero, and the CDF is NaN inside the support (#2099)."""
    parameters = {key: np.asarray(value) for key, value in {**_PEARSON, "prob_zero": 0.0, "skew": skew}.items()}
    inside = parameters["loc"] + np.sign(skew)
    assert np.isnan(pearson_family.cdf(np.atleast_1d(inside), parameters)).all()
    with np.errstate(all="raise"):  # the predicate itself must stay silent
        assert not pearson_family.usable(parameters).any()


@pytest.mark.parametrize("skew", [1e-200, -1e-200, 1e150, -1e150])
def test_an_extreme_pearson_skew_the_cdf_can_score_is_usable(skew: float) -> None:
    """A tiny skew is usable too, and testing it raises nothing under a strict error policy (#2099)."""
    parameters = {key: np.asarray(value) for key, value in {**_PEARSON, "prob_zero": 0.0, "skew": skew}.items()}
    inside = parameters["loc"] + np.sign(skew)
    assert np.isfinite(pearson_family.cdf(np.atleast_1d(inside), parameters)).all()
    with np.errstate(all="raise"):
        assert pearson_family.usable(parameters).all()


def test_pearson_usable_requires_a_fitted_step_and_a_finite_prob_zero() -> None:
    """``isfinite(prob_zero)`` joins Pearson's ``usable`` predicate (#1832), as it did gamma's."""
    params = {
        "prob_zero": np.array([0.1, np.nan, 0.1, 0.1, 0.1]),
        "loc": np.array([5.0, 5.0, 0.0, 5.0, 5.0]),
        "scale": np.array([2.0, 2.0, 0.0, -1.0, np.inf]),
        "skew": np.array([1.0, 1.0, 0.0, 1.0, 1.0]),
    }
    np.testing.assert_array_equal(pearson_family.usable(params), [True, False, False, False, False])

    values = np.random.default_rng(1832).gamma(2.0, 15.0, (20, 12))
    prob_zero = np.zeros(12)
    prob_zero[3] = np.nan
    diagnostics = compute.fit_diagnostics(
        values,
        Distribution.pearson,
        2000,
        2000,
        2019,
        compute.Periodicity.monthly,
        fitting_params={
            "prob_zero": prob_zero,
            "loc": np.full(12, 30.0),
            "scale": np.full(12, 15.0),
            "skew": np.full(12, 1.0),
        },
    )
    assert np.isnan(diagnostics.ks_statistic[3])
    assert np.isnan(diagnostics.ks_p_value[3])
    assert np.isfinite(diagnostics.ks_statistic[0])


def test_pearson_ppf_logpdf_and_zero_mass_match_definitions() -> None:
    u = np.linspace(0.05, 0.95, 19)
    q = pearson_family.ppf(u, _PEARSON)
    np.testing.assert_allclose(pearson_family.cdf(q, _PEARSON), u, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(
        pearson_family.logpdf(q, _PEARSON), scipy.stats.pearson3.logpdf(q, 1.2, loc=30.0, scale=25.0)
    )

    fitted = {
        "prob_zero": np.array([0.15, 0.0]),
        "loc": np.full(2, 30.0),
        "scale": np.full(2, 25.0),
        "skew": np.full(2, 1.2),
    }
    below_zero = scipy.stats.pearson3.cdf(0.0, 1.2, loc=30.0, scale=25.0)
    # m = p0 + (1 - p0) F(0): the fitted mass below zero joins the point mass
    np.testing.assert_allclose(
        pearson_family.zero_mass(fitted), [0.15 + 0.85 * below_zero, below_zero], rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize(("dtype", "reaches_the_kernel"), [(np.float64, True), (np.float32, False)])
def test_pearson_zero_mass_scores_f_of_zero_in_the_values_dtype(
    monkeypatch: pytest.MonkeyPatch, dtype: type[np.floating], reaches_the_kernel: bool
) -> None:
    """``zero_mass`` keeps the transform's CDF backend: float32 values stay off the Rust kernel."""
    recorder = conftest.NativeRecorder(conftest.import_native())
    monkeypatch.setattr(compute, "_native", recorder)
    fitted = {
        "prob_zero": np.array([0.15, 0.0]),
        "loc": np.full(2, 30.0),
        "scale": np.full(2, 25.0),
        "skew": np.full(2, 1.2),
    }

    with np.errstate(all="ignore"):
        pearson_family.zero_mass(fitted, dtype)

    assert ("pearson_cdf" in recorder.calls) is reaches_the_kernel


@pytest.mark.parametrize("distribution", list(_distributions.FAMILIES), ids=lambda distribution: distribution.value)
def test_only_pearson_sets_the_pearson_specific_flags(distribution: Distribution) -> None:
    """``fitted_mass_below_zero``, ``keeps_masked`` and ``log_label`` replaced name checks that were true for Pearson only."""
    entry = _distributions.FAMILIES[distribution]
    expected = (True, True, "pearson3") if distribution is Distribution.pearson else (False, False, None)
    flags = (entry.fitted_mass_below_zero, entry.keeps_masked, entry.log_label)
    assert flags == expected


def test_a_masked_input_keeps_its_values_for_pearson_and_is_filled_with_nan_for_gamma() -> None:
    """``Family.keeps_masked``: Pearson's established masked-array semantics, unlike every other transform."""
    values = np.random.default_rng(3).gamma(2.0, 30.0, (40, 12))
    mask = np.zeros(values.shape, dtype=bool)
    mask[:4, :] = True
    mask[5, 3] = True
    masked = np.ma.array(values, mask=mask)

    pearson_scores = compute.transform_fitted_pearson(masked, 1981, 1981, 2020, compute.Periodicity.monthly)
    gamma_scores = compute.transform_fitted_gamma(masked, 1981, 1981, 2020, compute.Periodicity.monthly)

    assert np.isfinite(pearson_scores[mask]).all()
    assert np.isnan(gamma_scores[mask]).all()


def test_the_compute_names_of_the_pearson_fit_are_the_family_modules() -> None:
    """The public ``compute`` names stay, and they are the family module's objects."""
    assert compute.MIN_NON_ZERO_VALUES_FOR_PEARSON == pearson_family.MIN_NON_ZERO_VALUES_FOR_PEARSON == 4
    assert compute.calculate_time_step_params is pearson_family.calculate_time_step_params


def test_pearson_module_can_be_imported_before_compute() -> None:
    """Importing ``_distributions.pearson`` in a fresh interpreter must not trigger an import cycle."""
    package = Path(_distributions.__file__).parent.parent
    code = (
        "import sys, types\n"
        "package = types.ModuleType('climate_indices')\n"
        f"package.__path__ = [{str(package)!r}]\n"
        "sys.modules['climate_indices'] = package\n"
        "import climate_indices._distributions.pearson as pearson\n"
        "from climate_indices import compute\n"
        "assert compute._distributions.FAMILIES[compute.Distribution.pearson].transform is pearson.transform\n"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


_GLO = {"loc": 3.0, "scale": 2.0, "shape": 0.2}


def _glo_cdf_reference(x: np.ndarray, loc: float, scale: float, shape: float) -> np.ndarray:
    """Hosking's ``cdfglo`` through ``expit``, written apart from the family's ``1 / (1 + exp(-y))``."""
    with np.errstate(all="ignore"):
        z = (x - loc) / scale
        argument = 1.0 - shape * z
        y = z if abs(shape) <= 1e-6 else -np.log(np.where(argument > 0.0, argument, 1.0)) / shape
        inside = (argument > 0.0) | (abs(shape) <= 1e-6)
        outside = 1.0 if shape > 0.0 else 0.0
        return np.where(np.isnan(x), np.nan, np.where(inside, scipy.special.expit(y), outside))


@pytest.mark.parametrize("use_native", [False, True], ids=["python", "native"])
def test_loglogistic_cdf_matches_the_reference_and_reaches_the_kernel_only_under_the_ignore_policy(
    monkeypatch: pytest.MonkeyPatch, use_native: bool
) -> None:
    """One series and a block match ``cdfglo`` on both backends, and the kernel is recorded for each layout."""
    recorder = conftest.NativeRecorder(conftest.import_native()) if use_native else None
    monkeypatch.setattr(compute, "_native", recorder)
    # 13.0 is the support's upper end (loc + scale / shape), so the last finite values lie beyond it
    sample = np.array([-5.0, 0.0, 0.5, 10.0, 12.9, 13.0, 40.0, np.nan])
    sample.setflags(write=False)
    expected = _glo_cdf_reference(sample, 3.0, 2.0, 0.2)

    # the default policy keeps the caller's reporting, so the kernel declines and NumPy answers
    python_result = loglogistic_family.cdf(sample, _GLO)
    np.testing.assert_allclose(python_result, expected, rtol=1e-12, atol=1e-12)
    assert np.isnan(python_result[-1])
    assert python_result[-1 - 1] == 1.0
    if recorder is not None:
        assert not recorder.calls

    with conftest.native_errstate({"loglogistic_cdf"}):
        native_result = loglogistic_family.cdf(sample, _GLO)
        np.testing.assert_allclose(native_result, expected, rtol=1e-10, atol=1e-10)
        assert np.isnan(native_result[-1])
        if recorder is not None:
            assert recorder.calls == {"loglogistic_cdf"}
            recorder.calls.clear()

        block = np.column_stack([sample, sample * 2.0])
        block_parameters = {"loc": np.array([3.0, 5.0]), "scale": np.array([2.0, 4.0]), "shape": np.array([0.2, -0.3])}
        expected_block = np.column_stack(
            [_glo_cdf_reference(block[:, 0], 3.0, 2.0, 0.2), _glo_cdf_reference(block[:, 1], 5.0, 4.0, -0.3)]
        )
        np.testing.assert_allclose(
            loglogistic_family.cdf(block, block_parameters), expected_block, rtol=1e-10, atol=1e-10
        )
        if recorder is not None:
            assert recorder.calls == {"loglogistic_cdf"}


def test_loglogistic_cdf_skips_the_kernel_gate_outside_the_ignore_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default policy goes straight to NumPy without building the arrays the kernel would take."""
    gate_calls: list[int] = []

    def gate(values: np.ndarray, *_arguments: object) -> None:
        gate_calls.append(values.ndim)

    monkeypatch.setattr(loglogistic_family, "_native_cdf", gate)
    series = np.arange(3.0)

    loglogistic_family.cdf(series, _GLO)
    assert not gate_calls

    with conftest.native_errstate({"loglogistic_cdf"}):  # the same call reaches the gate when the policy allows it
        loglogistic_family.cdf(series, _GLO)
    assert gate_calls


def test_the_shape_tolerance_is_inclusive_in_the_cdf_ppf_and_logpdf(monkeypatch: pytest.MonkeyPatch) -> None:
    """|shape| at the tolerance is the ordinary logistic; just past it, the generalized formula."""
    monkeypatch.setattr(compute, "_native", None)
    tolerance = loglogistic_family.SHAPE_TOLERANCE
    assert tolerance == 1e-6
    x = np.array([-8.0, 0.0, 9.0])
    logistic = {"loc": 0.5, "scale": 2.0}
    u = np.array([0.001, 0.5, 0.999])
    for shape in (tolerance, -tolerance):
        at = {**logistic, "shape": shape}
        # the generalized branch differs from the logistic by about 1e-7 here, so 1e-12 still tells them apart without
        # asking exp to agree to the last bit across NumPy's and SciPy's builds
        np.testing.assert_allclose(loglogistic_family.cdf(x, at), scipy.special.expit((x - 0.5) / 2.0), rtol=1e-12)
        np.testing.assert_array_equal(loglogistic_family.ppf(u, at), 0.5 + 2.0 * scipy.special.logit(u))
        np.testing.assert_allclose(
            loglogistic_family.logpdf(x, at), scipy.stats.logistic.logpdf(x, 0.5, 2.0), rtol=1e-12
        )
    past = {**logistic, "shape": 2 * tolerance}
    assert np.abs(loglogistic_family.cdf(x, past) - scipy.special.expit((x - 0.5) / 2.0)).max() > 1e-9
    assert np.abs(loglogistic_family.ppf(u, past) - (0.5 + 2.0 * scipy.special.logit(u))).max() > 1e-9
    assert np.abs(loglogistic_family.logpdf(x, past) - scipy.stats.logistic.logpdf(x, 0.5, 2.0)).max() > 1e-9


def test_loglogistic_ppf_logpdf_and_usable_match_definitions() -> None:
    u = np.linspace(0.05, 0.95, 19)
    q = loglogistic_family.ppf(u, _GLO)
    np.testing.assert_allclose(loglogistic_family.cdf(q, _GLO), u, rtol=1e-12, atol=1e-12)
    # the density is the CDF's slope, and -inf past the support (shape > 0 ends it above at loc + scale / shape = 13)
    step = 1e-6
    slope = (loglogistic_family.cdf(q + step, _GLO) - loglogistic_family.cdf(q - step, _GLO)) / (2 * step)
    np.testing.assert_allclose(np.exp(loglogistic_family.logpdf(q, _GLO)), slope, rtol=1e-6)
    assert np.isneginf(loglogistic_family.logpdf(np.array([13.0, 20.0]), _GLO)).all()

    params = {
        "loc": np.array([0.0, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, np.inf]),
        "scale": np.array([1.0, 1.0, 0.0, -1.0, 1.0, 1.0, 1.0, 1.0]),
        "shape": np.array([0.5, 0.5, 0.5, 0.5, 1.0, -1.0, np.nan, 0.5]),
    }
    np.testing.assert_array_equal(
        loglogistic_family.usable(params), [True, False, False, False, False, False, False, False]
    )


def test_an_all_missing_input_is_returned_as_it_is() -> None:
    """The transform checks for missing values before it reads the fit, so even a float32 input keeps its type."""
    values = np.full((2, 12), np.nan, dtype=np.float32)
    parameters = {"loc": np.zeros(12), "scale": np.ones(12), "shape": np.zeros(12)}
    result = loglogistic_family.transform(None, values, parameters, None, "normal", "classic")
    assert result is values


@pytest.mark.parametrize(
    "bad",
    [{"shape": np.nan}, {"shape": np.inf}, {"loc": np.nan}, {"scale": np.nan}],
    ids=["nan-shape", "inf-shape", "nan-loc", "nan-scale"],
)
def test_the_cdf_is_missing_where_a_parameter_is_not_finite(bad: dict[str, float]) -> None:
    """The removed suitability copy returned an artefact 0 or 1 there; ``usable`` keeps those fits out of every score."""
    parameters = {**_GLO, **bad}
    x = np.array([-5.0, 0.3, 2.0, 12.0])
    assert np.isnan(loglogistic_family.cdf(x, parameters)).all()
    assert not loglogistic_family.usable({key: np.asarray(value) for key, value in parameters.items()}).any()


def test_the_ppf_and_logpdf_follow_their_limits_at_the_ends_and_at_unusable_parameters() -> None:
    # shape 0.2 bounds the support above at loc + scale / shape = 13 and leaves it open below
    u = np.array([0.0, 1.0, np.nan, 1.5, -0.1])
    np.testing.assert_array_equal(loglogistic_family.ppf(u, _GLO), [-np.inf, 13.0, np.nan, np.nan, np.nan])
    x = np.array([-5.0, 0.3, 2.0])
    for scale in (0.0, -1.0, np.nan):
        assert not np.isfinite(loglogistic_family.logpdf(x, {**_GLO, "scale": scale})).any()


def test_the_loglogistic_entry_has_no_zero_mass_or_fallback() -> None:
    entry = _distributions.FAMILIES[Distribution.loglogistic]
    assert entry.masses == ()
    assert entry.fitting_method == "l_moments"
    assert not entry.supports_diagnostics
    assert not entry.has_fallback
    assert not entry.zero_mass
    assert all(function is not None for function in (entry.cdf, entry.ppf, entry.logpdf, entry.usable)), (
        "suitability reads all four"
    )


def test_loglogistic_module_can_be_imported_before_compute() -> None:
    """Importing ``_distributions.loglogistic`` in a fresh interpreter must not trigger an import cycle."""
    package = Path(_distributions.__file__).parent.parent
    code = (
        "import sys, types\n"
        "package = types.ModuleType('climate_indices')\n"
        f"package.__path__ = [{str(package)!r}]\n"
        "sys.modules['climate_indices'] = package\n"
        "import climate_indices._distributions.loglogistic as loglogistic\n"
        "from climate_indices import compute\n"
        "assert compute._distributions.FAMILIES[compute.Distribution.loglogistic].transform is loglogistic.transform\n"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


def test_every_suitability_candidate_family_carries_its_math() -> None:
    """``suitability`` reads each candidate's CDF, PPF, log-density, usability and estimator label from the table."""
    candidates = {member for route in suitability._ROUTE_CANDIDATES.values() for member in route}
    assert Distribution.gev in candidates, "the route table no longer names GEV, so this test guards nothing"
    for member in candidates:
        entry = _distributions.FAMILIES[member]
        assert all(function is not None for function in (entry.cdf, entry.ppf, entry.logpdf, entry.usable)), member
        assert entry.fitting_method is not None, member


_GEV = {"loc": 3.0, "scale": 2.0, "shape": 0.2}


def _gev_cdf_reference(x: np.ndarray, loc: float, scale: float, shape: float, *, log1p: bool = True) -> np.ndarray:
    """The arithmetic of the deleted ``compute._gev_fit``, step for step, so the last bit is what is compared.

    ``log1p=False`` writes ``log(1 - k z)`` instead: the same function, rounded differently.
    """
    with np.errstate(all="ignore"):
        z = (x - loc) / scale
        shape_z = shape * z
        stretched = -np.log1p(-shape_z) if log1p else -np.log(1.0 - shape_z)
        y = z if shape == 0.0 else stretched / shape
        probabilities = np.exp(-np.exp(-y))
    return np.where(shape_z >= 1.0, 1.0 if shape > 0.0 else 0.0, probabilities)


_GEV_GRID = np.linspace(-40.0, 60.0, 20001)


@pytest.mark.parametrize("shape", [-0.4, -1e-3, 0.0, 1e-3, 0.1, 0.4])
def test_the_gev_cdf_is_the_arithmetic_of_the_deleted_transform_to_the_last_bit(shape: float) -> None:
    parameters = {"loc": 3.0, "scale": 2.0, "shape": shape}
    reference = _gev_cdf_reference(_GEV_GRID, 3.0, 2.0, shape)
    np.testing.assert_array_equal(gev_family.cdf(_GEV_GRID, parameters), reference)
    probability = gev_family.transform(None, _GEV_GRID, parameters, None, "probability", "classic")
    np.testing.assert_array_equal(probability, reference)
    if shape != 0.0:
        # control: the grid tells ``log1p`` from ``log(1 - k z)`` by their last bits, so the equality above would
        # fail if the family used another form
        assert (reference != _gev_cdf_reference(_GEV_GRID, 3.0, 2.0, shape, log1p=False)).any()


def test_suitability_scores_gev_through_the_transforms_cdf() -> None:
    """``suitability`` and the index share one GEV CDF, so a goodness-of-fit statistic agrees with the index to the bit."""
    for shape in (-0.4, 0.1, 0.4):
        parameters = {
            "loc": np.full(_GEV_GRID.shape, 3.0),
            "scale": np.full(_GEV_GRID.shape, 2.0),
            "shape": np.full(_GEV_GRID.shape, shape),
        }
        scored = suitability._continuous_cdf(Distribution.gev, _GEV_GRID, parameters)
        np.testing.assert_array_equal(scored, _gev_cdf_reference(_GEV_GRID, 3.0, 2.0, shape))
        # the one intended numerical move: the descent from SciPy's CDF changes only the last bit
        scipy_scored = scipy.stats.genextreme.cdf(_GEV_GRID, shape, loc=3.0, scale=2.0)
        assert np.abs(scored - scipy_scored).max() <= 2 * np.finfo(np.float64).eps


@pytest.mark.parametrize(
    "parameters",
    [
        {"loc": 0.0, "scale": 1.0, "shape": 0.0},
        {"loc": 0.0, "scale": 1.0, "shape": 0.5},
        {"loc": 0.0, "scale": 1.0, "shape": -0.5},
        {"loc": 0.0, "scale": 0.0, "shape": 0.1},
        {"loc": np.inf, "scale": 1.0, "shape": 0.1},
        {"loc": 0.0, "scale": 1.0, "shape": np.inf},
        {"loc": 0.0, "scale": 1.0, "shape": np.nan},
    ],
    ids=["gumbel", "upper-end", "lower-end", "zero-scale", "inf-loc", "inf-shape", "nan-shape"],
)
def test_the_gev_cdf_gives_the_same_values_under_a_raising_numpy_error_policy(parameters: dict[str, float]) -> None:
    """The transform runs under whatever policy the caller set, so every edge must be silenced inside the CDF itself."""
    x = np.array([-100.0, 0.0, 2.0, 3.0, 100.0, np.nan])
    with np.errstate(all="ignore"):
        expected = gev_family.cdf(x, parameters)
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(gev_family.cdf(x, parameters), expected)


def test_gev_ppf_logpdf_and_usable_match_definitions() -> None:
    u = np.linspace(0.05, 0.95, 19)
    q = gev_family.ppf(u, _GEV)
    np.testing.assert_allclose(gev_family.cdf(q, _GEV), u, rtol=1e-12, atol=1e-12)
    # the density is the CDF's slope, and -inf past the finite end (shape > 0 ends the support above at
    # loc + scale / shape = 13)
    step = 1e-6
    slope = (gev_family.cdf(q + step, _GEV) - gev_family.cdf(q - step, _GEV)) / (2 * step)
    np.testing.assert_allclose(np.exp(gev_family.logpdf(q, _GEV)), slope, rtol=1e-6)
    assert np.isneginf(gev_family.logpdf(np.array([13.0, 20.0]), _GEV)).all()

    params = {
        "loc": np.array([0.0, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, np.inf, 0.0]),
        "scale": np.array([1.0, 1.0, 0.0, -1.0, np.nan, 1.0, 1.0, 1.0, 1.0]),
        "shape": np.array([1.5, 0.5, 0.5, 0.5, 0.5, np.nan, np.inf, 0.5, -1.5]),
    }
    # a shape of 1.5 is usable, unlike the log-logistic's: the GEV has no |shape| < 1 limit
    np.testing.assert_array_equal(
        gev_family.usable(params), [True, False, False, False, False, False, False, False, True]
    )


def test_a_gev_all_missing_input_is_returned_as_it_is() -> None:
    """The transform checks for missing values before it reads the fit, so even a float32 input keeps its type."""
    values = np.full((2, 12), np.nan, dtype=np.float32)
    parameters = {"loc": np.zeros(12), "scale": np.ones(12), "shape": np.zeros(12)}
    assert gev_family.transform(None, values, parameters, None, "normal", "classic") is values


@pytest.mark.parametrize("bad", ["loc", "scale", "shape"])
def test_the_gev_cdf_is_missing_where_a_parameter_is_missing(bad: str) -> None:
    parameters = {**_GEV, bad: np.nan}
    assert np.isnan(gev_family.cdf(np.array([-5.0, 0.3, 2.0, 12.0]), parameters)).all()


def test_gev_fits_the_cdf_cannot_score_are_not_usable() -> None:
    """A zero or negative scale and an infinite parameter give the CDF a number that is no probability of anything."""
    x = np.array([0.5, 3.0])
    for bad in ({"scale": 0.0}, {"scale": -2.0}, {"loc": np.inf}, {"shape": np.inf}):
        parameters = {key: np.asarray(value) for key, value in {**_GEV, **bad}.items()}
        assert not gev_family.usable(parameters).any(), bad
        transformed = gev_family.transform(None, x, parameters, None, "probability", "classic")
        assert np.isnan(transformed).all(), bad


@pytest.mark.parametrize(("shape", "end", "beyond"), [(0.5, 2.0, 1.0), (-0.5, -2.0, 0.0)])
def test_a_value_at_or_past_the_gev_finite_end_has_probability_one_or_zero(
    shape: float, end: float, beyond: float
) -> None:
    """The distribution ends at loc + scale / shape (above for shape > 0, below for shape < 0); the log1p there is NaN."""
    x = np.array([end, 1.5 * end, 50.0 * end])
    result = gev_family.cdf(x, {"loc": 0.0, "scale": 1.0, "shape": shape})
    np.testing.assert_array_equal(result, [beyond, beyond, beyond])


def test_a_zero_gev_shape_is_the_gumbel_limit_exactly() -> None:
    x = np.linspace(-6.0, 20.0, 53)
    z = (x - 3.0) / 2.0
    for zero in (0.0, -0.0):
        np.testing.assert_array_equal(gev_family.cdf(x, {**_GEV, "shape": zero}), np.exp(-np.exp(-z)))


def test_the_gev_entry_has_no_zero_mass_or_fallback() -> None:
    entry = _distributions.FAMILIES[Distribution.gev]
    assert entry.keys == ("loc", "scale", "shape")
    assert entry.masses == ()
    assert entry.fitting_method == "l_moments"
    assert not entry.supports_diagnostics
    assert not entry.has_fallback
    assert entry.zero_mass is None
    assert all(function is not None for function in (entry.cdf, entry.ppf, entry.logpdf, entry.usable)), (
        "suitability reads all four"
    )


@pytest.mark.parametrize("distribution", [Distribution.gev, Distribution.loglogistic])
def test_a_location_scale_shape_family_fits_only_when_nothing_is_supplied(
    monkeypatch: pytest.MonkeyPatch, distribution: Distribution
) -> None:
    """Both families resolve their parameters themselves, through the public ``compute`` fit so a patch of it counts."""
    fitted = (np.full(12, 1.0), np.full(12, 2.0), np.full(12, 0.1))
    calls: list[tuple[np.ndarray, tuple[object, ...]]] = []

    def fit(values: np.ndarray, *window: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        calls.append((values, window))
        return fitted

    monkeypatch.setattr(compute, f"{distribution.value}_parameters", fit)
    resolve = _distributions.family(distribution).resolve
    mask = np.zeros((2, 12), dtype=bool)
    mask[0, 0] = mask[1, 1] = True
    values = np.ma.masked_array(np.arange(24.0).reshape(2, 12), mask=mask)
    monthly = compute.Periodicity.monthly

    parameters, sample = resolve(values, {}, 1990, 1991, 1992, monthly)
    assert sample is None
    assert [parameters[key] for key in ("loc", "scale", "shape")] == list(fitted)
    ((passed, window),) = calls
    # a mask is a missing marker, so the fit sees NaN where the mask was and an ordinary array
    assert not np.ma.isMaskedArray(passed)
    assert np.isnan(passed[0, 0])
    assert np.isnan(passed[1, 1])
    assert passed[0, 1] == 1.0
    assert window == (1990, 1991, 1992, monthly)

    supplied = {"loc": np.zeros(12), "scale": np.ones(12), "shape": np.zeros(12)}
    parameters, sample = resolve(values, supplied, 1990, 1991, 1992, monthly)
    assert sample is None
    assert all(parameters[key] is supplied[key] for key in supplied)
    assert len(calls) == 1, "a supplied set is not refitted"


def test_compute_gev_parameters_delegates_the_fit_to_the_family(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[tuple[int, ...], int]] = []
    real = gev_family.fit_parameters

    def spy(block: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        seen.append((block.shape, steps))
        return real(block, steps)

    monkeypatch.setattr(gev_family, "fit_parameters", spy)
    values = scipy.stats.genextreme.rvs(-0.1, loc=10.0, scale=2.0, size=30 * 12, random_state=1)
    compute.gev_parameters(values.reshape(30, 12), 1990, 1990, 2019, compute.Periodicity.monthly)
    assert seen == [((30, 12), 12)]


def test_gev_fit_parameters_counts_its_fits_and_zeroes_a_step_it_cannot_fit() -> None:
    # a fixed quantile grid, not a sampled draw: the exact failure count below must not move with SciPy's sampler
    quantiles = np.linspace(0.02, 0.98, 40)[:, np.newaxis] * np.ones((1, 3))
    block = gev_family.ppf(quantiles, {"loc": np.full(3, 10.0), "scale": np.full(3, 2.0), "shape": np.full(3, -0.1)})
    block[:, 1] = 5.0  # a constant step has no L-scale, so no GEV
    locs, scales, shapes, failed, total = gev_family.fit_parameters(block, 3)
    assert (failed, total) == (1, 3)
    assert locs[1] == scales[1] == shapes[1] == 0.0
    assert scales[0] > 0.0
    assert scales[2] > 0.0

    spatial = np.stack([block, block], axis=-1)  # two identical cells: (years, steps, cells)
    cell_locs, cell_scales, cell_shapes, failed, total = gev_family.fit_parameters(spatial, 3)
    assert (failed, total) == (2, 6)
    for cell in range(2):
        np.testing.assert_allclose(cell_locs[:, cell], locs, rtol=1e-12)
        np.testing.assert_allclose(cell_scales[:, cell], scales, rtol=1e-12)
        np.testing.assert_allclose(cell_shapes[:, cell], shapes, rtol=1e-12)


def test_gev_module_can_be_imported_before_compute() -> None:
    """Importing ``_distributions.gev`` in a fresh interpreter must not trigger an import cycle."""
    package = Path(_distributions.__file__).parent.parent
    code = (
        "import sys, types\n"
        "package = types.ModuleType('climate_indices')\n"
        f"package.__path__ = [{str(package)!r}]\n"
        "sys.modules['climate_indices'] = package\n"
        "import climate_indices._distributions.gev as gev\n"
        "from climate_indices import compute\n"
        "assert compute._distributions.FAMILIES[compute.Distribution.gev].transform is gev.transform\n"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("distribution", list(_distributions.FAMILIES), ids=lambda distribution: distribution.value)
def test_only_beta_sets_validate_support(distribution: Distribution) -> None:
    """The table names beta as the one family ``compute._prepare_transform`` validates before resolution.

    The ordering the field exists to create is pinned in ``tests/test_fitted_distribution.py``.
    """
    entry = _distributions.FAMILIES[distribution]
    assert (entry.validate_support is not None) is (distribution is Distribution.beta)


def test_beta_cdf_matches_scipys_at_and_outside_the_boundaries() -> None:
    """A value outside [0, 1] scores at the boundary CDF, 0 below it and 1 above, as the transform has always done."""
    x = np.array([-2.0, -1e-13, 0.0, 0.2, 0.5, 1.0, 1.0 + 1e-13, 3.0, np.inf, -np.inf, np.nan])
    parameters = {"alpha": np.full(x.shape, 2.0), "beta": np.full(x.shape, 5.0)}
    result = beta_family.cdf(x, parameters)
    np.testing.assert_array_equal(result, scipy.stats.beta.cdf(x, a=2.0, b=5.0))
    assert result[x < 0.0].tolist() == [0.0, 0.0, 0.0]
    assert result[x > 1.0].tolist() == [1.0, 1.0, 1.0]
    assert np.isnan(result[-1])


def test_a_beta_fit_only_when_nothing_is_supplied(monkeypatch: pytest.MonkeyPatch) -> None:
    """``resolve`` fills a mask before the fit, passes the window through, and never refits a supplied pair."""
    fitted = (np.full(12, 1.0), np.full(12, 2.0), np.full(12, 0.1), np.full(12, 0.2))
    calls: list[tuple[np.ndarray, tuple[object, ...]]] = []

    def fit(values: np.ndarray, *window: object) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        calls.append((values, window))
        return fitted

    monkeypatch.setattr(compute, "beta_parameters", fit)
    resolve = _distributions.family(Distribution.beta).resolve
    mask = np.zeros((2, 12), dtype=bool)
    mask[0, 0] = mask[1, 1] = True
    values = np.ma.masked_array(np.full((2, 12), 0.5), mask=mask)
    monthly = compute.Periodicity.monthly

    parameters, sample = resolve(values, {}, 1990, 1991, 1992, monthly)
    assert sample is None
    assert [parameters[key] for key in ("alpha", "beta", "prob_zero", "prob_one")] == list(fitted)
    ((passed, window),) = calls
    # a mask is a missing marker, so the fit sees NaN where the mask was and an ordinary array
    assert not np.ma.isMaskedArray(passed)
    assert np.isnan(passed[0, 0])
    assert np.isnan(passed[1, 1])
    assert passed[0, 1] == 0.5
    assert window == (1990, 1991, 1992, monthly)

    supplied = {
        "alpha": np.full(12, 1.0),
        "beta": np.full(12, 2.0),
        "prob_zero": np.full(12, 0.1),
        "prob_one": np.full(12, 0.2),
    }
    parameters, sample = resolve(values, supplied, 1990, 1991, 1992, monthly)
    assert sample is None
    assert all(parameters[key] is supplied[key] for key in supplied)
    assert len(calls) == 1, "a supplied set is not refitted"


def test_compute_beta_parameters_delegates_the_fit_to_the_family(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[int, ...]] = []
    real = beta_family.fit_parameters

    def spy(block: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        seen.append(block.shape)
        return real(block)

    monkeypatch.setattr(beta_family, "fit_parameters", spy)
    values = np.random.default_rng(1).beta(2.0, 3.0, size=(30, 12))
    compute.beta_parameters(values, 1990, 1990, 2019, compute.Periodicity.monthly)
    assert seen == [(30, 12)]


def test_the_beta_entry_runs_the_modules_functions_and_has_no_zero_mass_or_fallback() -> None:
    entry = _distributions.FAMILIES[Distribution.beta]
    assert entry.validate is beta_family.validate
    assert entry.resolve is beta_family.resolve
    assert entry.transform is beta_family.transform
    assert entry.validate_support is beta_family.validate_support
    assert entry.cdf is beta_family.cdf
    assert entry.keys == ("alpha", "beta", "prob_zero", "prob_one")
    assert entry.masses == ("prob_zero", "prob_one")
    assert entry.shapes_broadcast
    assert not entry.has_zero_mass
    assert not entry.has_fallback
    assert not entry.supports_diagnostics
    assert not entry.keeps_sample
    assert entry.zero_mass is None
    assert entry.refit_usable is None


def test_beta_is_no_suitability_candidate_and_only_its_cdf_is_reachable() -> None:
    """The entry supplies the ``cdf`` its transform uses and nothing else; the route table keeps beta out (ADR-0028)."""
    entry = _distributions.FAMILIES[Distribution.beta]
    assert (entry.ppf, entry.logpdf, entry.usable, entry.fitting_method) == (None, None, None, None)
    parameters = {"alpha": np.full(1, 2.0), "beta": np.full(1, 3.0)}
    x = np.full(1, 0.25)
    with pytest.raises(ValueError, match="no likelihood"):
        suitability._log_density(Distribution.beta, x, parameters)
    with pytest.raises(ValueError, match="no likelihood"):
        suitability._usable(Distribution.beta, parameters)
    with pytest.raises(ValueError, match="no likelihood"):
        suitability._continuous_ppf(Distribution.beta, x, parameters)
    with pytest.raises(ValueError, match="no fitting method"):
        suitability._fitting_method(Distribution.beta)
    np.testing.assert_array_equal(
        suitability._continuous_cdf(Distribution.beta, x, parameters),
        scipy.stats.beta.cdf(x, a=2.0, b=3.0),
    )
    for index, allowed in suitability._ROUTE_CANDIDATES.items():
        assert Distribution.beta not in allowed
        with pytest.raises(InvalidArgumentError, match="not a likelihood-based candidate"):
            suitability._resolve_candidates(index, [Distribution.beta])


def test_beta_module_can_be_imported_before_compute() -> None:
    """Importing ``_distributions.beta`` in a fresh interpreter must not trigger an import cycle."""
    package = Path(_distributions.__file__).parent.parent
    code = (
        "import sys, types\n"
        "package = types.ModuleType('climate_indices')\n"
        f"package.__path__ = [{str(package)!r}]\n"
        "sys.modules['climate_indices'] = package\n"
        "import climate_indices._distributions.beta as beta\n"
        "from climate_indices import compute\n"
        "assert compute._distributions.FAMILIES[compute.Distribution.beta].transform is beta.transform\n"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


def test_the_empirical_entry_runs_the_modules_functions_and_keeps_its_sample() -> None:
    entry = _distributions.FAMILIES[Distribution.empirical]
    assert entry.validate is empirical_family.validate
    assert entry.resolve is empirical_family.resolve
    assert entry.transform is empirical_family.transform
    assert entry.keys == ()
    assert entry.masses == ()
    assert entry.keeps_sample
    # a rank has no distribution function, so empirical is no suitability candidate (the beta precedent)
    assert (entry.cdf, entry.ppf, entry.logpdf, entry.usable) == (None, None, None, None)


def test_empirical_module_can_be_imported_before_compute() -> None:
    """Importing ``_distributions.empirical`` in a fresh interpreter must not trigger an import cycle."""
    package = Path(_distributions.__file__).parent.parent
    code = (
        "import sys, types\n"
        "package = types.ModuleType('climate_indices')\n"
        f"package.__path__ = [{str(package)!r}]\n"
        "sys.modules['climate_indices'] = package\n"
        "import climate_indices._distributions.empirical as empirical\n"
        "from climate_indices import compute\n"
        "assert compute._distributions.FAMILIES[compute.Distribution.empirical].transform is empirical.transform\n"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


# ten years of one calendar step: the rank minimum, with a tie at 2.0
_RANK_CALIBRATION = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])[:, None]


@pytest.mark.parametrize("use_native", [False, True], ids=["python", "native"])
@pytest.mark.parametrize("output_scale", ["probability", "bounded", "normal"])
def test_rank_is_the_plotting_position_with_ties_at_the_maximum_rank(
    monkeypatch: pytest.MonkeyPatch, use_native: bool, output_scale: compute.OutputScale
) -> None:
    """``p = (1 + k) / (n + 2)`` with ``k`` the count at or below the value, so no value reaches 0 or 1."""
    recorder = conftest.NativeRecorder(conftest.import_native()) if use_native else None
    monkeypatch.setattr(compute, "_native", recorder)
    # k = 0 (below the minimum), 3 (the tie at 2.0 takes its maximum rank), 6, 10, 10 (above the maximum), missing
    values = np.array([[0.0], [2.0], [5.5], [9.0], [10.0], [np.nan]])
    probability = np.array([[1 / 12], [4 / 12], [7 / 12], [11 / 12], [11 / 12], [np.nan]])
    expected = {
        "probability": probability,
        "bounded": 2.0 * probability - 1.0,
        "normal": scipy.special.ndtri(probability),
    }[output_scale]

    # the native dispatch declines unless NumPy ignores floating-point errors (the reporting policy)
    errstate = conftest.native_errstate({"empirical_transform"}) if use_native else np.errstate(all="ignore")
    with errstate:
        result = empirical_family.rank(values, _RANK_CALIBRATION, output_scale)

    if output_scale == "normal":
        np.testing.assert_allclose(result, expected, rtol=1e-14, atol=0.0)
    else:
        np.testing.assert_array_equal(result, expected)
    assert (recorder.calls if recorder else set()) == ({"empirical_transform"} if use_native else set())


@pytest.mark.parametrize("use_native", [False, True], ids=["python", "native"])
def test_rank_needs_ten_valid_calibration_values_at_a_step(monkeypatch: pytest.MonkeyPatch, use_native: bool) -> None:
    recorder = conftest.NativeRecorder(conftest.import_native()) if use_native else None
    monkeypatch.setattr(compute, "_native", recorder)
    calibration = np.tile(np.arange(10.0)[:, None], (1, 2))
    calibration[0, 1] = np.nan  # the second step keeps nine valid values
    values = np.full((1, 2), 4.5)

    errstate = conftest.native_errstate({"empirical_transform"}) if use_native else np.errstate(all="ignore")
    with errstate:
        result = empirical_family.rank(values, calibration, "probability")

    assert result[0, 0] == 6 / 12  # 0..4 are at or below 4.5
    assert np.isnan(result[0, 1])
    assert (recorder.calls if recorder else set()) == ({"empirical_transform"} if use_native else set())


def test_a_masked_entry_is_missing_in_both_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """NumPy reads a masked element's data in the count but excludes it from the valid count."""
    monkeypatch.setattr(compute, "_native", None)
    mask = np.zeros((12, 1), dtype=bool)
    mask[-1, 0] = True
    sample = np.ma.array(np.arange(12.0)[:, None], mask=mask)

    # eleven valid calibration values, so the masked one is excluded from both counts: p = 12 / 13
    result = empirical_family.rank(np.full((1, 1), 100.0), sample, "probability")

    assert result[0, 0] == 12 / 13
    # an integer sample cannot carry NaN until it is promoted, and still excludes the masked value
    integer_sample = np.ma.array(np.arange(12).reshape(12, 1), mask=mask)
    assert empirical_family.rank(np.full((1, 1), 100), integer_sample, "probability")[0, 0] == 12 / 13
    masked_value = np.ma.array([[4.5]], mask=[[True]])
    assert np.isnan(empirical_family.rank(masked_value, np.arange(10.0)[:, None], "probability")[0, 0])
    # the pooled counts read the same arrays, so the fill must come before that branch too: a masked
    # entry that stayed in the count would take the contaminated step's probability to 1
    pooled_values = np.full((1, 8784), 100.0)
    pooled_mask = np.zeros((12, 8784), dtype=bool)
    pooled_mask[11, 5000] = True
    pooled_sample = np.ma.array(np.zeros((12, 8784)), mask=pooled_mask)
    filled_sample = np.where(pooled_mask, np.nan, 0.0)
    pooled = empirical_family.rank(pooled_values, pooled_sample, "probability", pool_window_days=3)

    np.testing.assert_array_equal(
        pooled, empirical_family.rank(pooled_values, filled_sample, "probability", pool_window_days=3)
    )
    assert np.all(pooled < 1.0)
    all_masked = np.ma.array(np.full((1, 8784), 4.5), mask=True)
    assert np.isnan(
        empirical_family.rank(
            all_masked, np.tile(np.arange(10.0)[:, None], (1, 8784)), "probability", pool_window_days=3
        )
    ).all()


def test_an_unmasked_masked_array_keeps_its_exact_integer_comparisons() -> None:
    """Promoting a masked-array container alone would collapse int64 values a float64 cannot separate."""
    large = 2**53
    sample = np.ma.array(np.full((12, 1), large + 1, dtype=np.int64), mask=False)

    # every calibration value is one above the target, so only the plotting position's offset remains
    assert empirical_family.rank(np.array([[large]], dtype=np.int64), sample, "probability")[0, 0] == 1 / 14


def test_a_fit_without_a_calibration_sample_is_rejected_before_the_kernel() -> None:
    """The pipeline's own guard is what a caller meets, so both owners of the message stay covered."""
    fit = compute.FittedDistribution(Distribution.empirical, {}, compute.Periodicity.monthly)

    with pytest.raises(ValueError, match="An empirical fit requires a Calibration Period sample"):
        fit.transform(np.ones((2, 12)))


def test_rank_writes_its_inverse_normal_into_the_counts_array(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hourly blocks make the counts the widest allocation in the pipeline, so the transform reuses them."""
    monkeypatch.setattr(compute, "_native", None)
    allocated: list[np.ndarray] = []

    def zeros(*args: object, **keywords: object) -> np.ndarray:
        array = np.zeros(*args, **keywords)  # type: ignore[call-overload]
        allocated.append(array)
        return array

    monkeypatch.setattr(empirical_family, "np", types.SimpleNamespace(**{**vars(np), "zeros": zeros}))

    result = empirical_family.rank(np.full((1, 1), 4.5), _RANK_CALIBRATION, "normal")

    # one input-sized array is allocated, and the result is that array, not a copy or a second one
    assert len(allocated) == 1
    assert result is allocated[0]


def test_the_empirical_entry_takes_no_parameters_and_resolves_to_the_calibration_sample() -> None:
    entry = _distributions.FAMILIES[Distribution.empirical]
    values = np.random.default_rng(1832).normal(size=(40, 12))

    entry.validate(values, {})
    with pytest.raises(InvalidArgumentError, match="no fitting parameters"):
        entry.validate(values, {"alpha": np.ones(12)})

    parameters, sample = entry.resolve(values, {}, 1981, 1991, 2000, compute.Periodicity.monthly)

    assert parameters == {}
    np.testing.assert_array_equal(sample, values[10:20])


def test_the_public_wrapper_hands_the_calibration_sample_and_its_options_to_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[tuple[int, ...], tuple[int, ...], str, dict[str, int]]] = []

    def kernel(values: np.ndarray, sample: np.ndarray, output_scale: str, **keywords: int) -> np.ndarray:
        seen.append((values.shape, sample.shape, output_scale, keywords))
        return np.zeros(values.shape)

    monkeypatch.setattr(empirical_family, "rank", kernel)

    compute.transform_fitted_empirical(np.ones((40, 12)), 1981, 1981, 2010, compute.Periodicity.monthly, "bounded")
    compute.transform_fitted_empirical(
        np.ones((12, 8784)), 2000, 2000, 2009, compute.Periodicity.hourly, pool_window_days=3, scale=2
    )

    assert seen == [
        ((40, 12), (30, 12), "bounded", {"pool_window_days": 0, "scale": 1}),
        ((12, 8784), (10, 8784), "normal", {"pool_window_days": 3, "scale": 2}),
    ]


@pytest.mark.parametrize("distribution", _BUILDING_FAMILIES, ids=lambda member: member.value)
def test_fit_and_standardize_ranks_only_the_family_that_keeps_its_sample(
    monkeypatch: pytest.MonkeyPatch, distribution: Distribution
) -> None:
    ranked: list[tuple[int, ...]] = []

    def kernel(values: np.ndarray, sample: np.ndarray, output_scale: str, **keywords: int) -> np.ndarray:
        ranked.append(sample.shape)
        return np.zeros(values.shape)

    monkeypatch.setattr(empirical_family, "rank", kernel)
    values = np.random.default_rng(1832).uniform(0.05, 0.95, (40, 12))  # inside every family's support

    compute.fit_and_standardize(values, distribution, 1981, 1981, 2010, compute.Periodicity.monthly)

    assert ranked == ([(30, 12)] if distribution is Distribution.empirical else [])


@pytest.mark.parametrize("distribution", _BUILDING_FAMILIES, ids=lambda member: member.value)
def test_an_all_missing_input_comes_back_unfitted_for_every_family(distribution: Distribution) -> None:
    values = np.full((40, 12), np.nan)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = compute.fit_and_standardize(values, distribution, 1981, 1981, 2010, compute.Periodicity.monthly)

    assert result is values


@pytest.mark.parametrize("distribution", list(Distribution), ids=lambda member: member.value)
def test_a_pool_window_pairs_only_with_the_family_that_keeps_its_sample(distribution: Distribution) -> None:
    hourly = compute.Periodicity.hourly
    if distribution is Distribution.empirical:
        compute._validate_pool_window_days(3, hourly, distribution)
    else:  # the SPAI-only members build no fit and are rejected the same way
        with pytest.raises(InvalidArgumentError, match="hourly empirical standardization"):
            compute._validate_pool_window_days(3, hourly, distribution)


def test_the_hourly_rule_keeps_its_own_name_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """``vocabulary`` is below ``_distributions``, so its hourly rule names empirical and cannot read the table."""
    gev = _distributions.FAMILIES[Distribution.gev]
    monkeypatch.setitem(_distributions.FAMILIES, Distribution.gev, dataclasses.replace(gev, keeps_sample=True))

    # the pool-window rule follows the table and admits the second sample family ...
    compute._validate_pool_window_days(3, compute.Periodicity.hourly, Distribution.gev)

    # ... which the hourly rule, one level down, still rejects by name
    values = np.random.default_rng(1832).uniform(0.1, 0.9, (12, 8784))
    with pytest.raises(InvalidArgumentError, match="Hourly periodicity supports only the empirical distribution"):
        compute.fit_and_standardize(
            values=values,
            distribution=Distribution.gev,
            data_start_year=2000,
            calibration_start_year=2000,
            calibration_end_year=2009,
            periodicity=compute.Periodicity.hourly,
        )


def test_the_pool_window_rule_reads_the_table_not_the_family_name(monkeypatch: pytest.MonkeyPatch) -> None:
    gev = _distributions.FAMILIES[Distribution.gev]
    monkeypatch.setitem(_distributions.FAMILIES, Distribution.gev, dataclasses.replace(gev, keeps_sample=True))

    compute._validate_pool_window_days(3, compute.Periodicity.hourly, Distribution.gev)

    empirical_entry = _distributions.FAMILIES[Distribution.empirical]
    monkeypatch.setitem(
        _distributions.FAMILIES, Distribution.empirical, dataclasses.replace(empirical_entry, keeps_sample=False)
    )
    with pytest.raises(InvalidArgumentError, match="hourly empirical standardization"):
        compute._validate_pool_window_days(3, compute.Periodicity.hourly, Distribution.empirical)


@pytest.mark.parametrize("distribution", list(Distribution), ids=lambda member: member.value)
def test_only_a_family_with_no_parameters_rejects_a_supplied_set(distribution: Distribution) -> None:
    params = {"alpha": np.ones(12)}
    if distribution is Distribution.empirical:
        with pytest.raises(
            InvalidArgumentError, match="The empirical distribution has no fitting parameters"
        ) as caught:
            compute._validate_empirical_fitting_params(distribution, params)
        assert caught.value.argument_name == "fitting_params"
        assert caught.value.argument_value == "['alpha']"
    else:
        compute._validate_empirical_fitting_params(distribution, params)
    compute._validate_empirical_fitting_params(distribution, None)
    compute._validate_empirical_fitting_params(distribution, {})


def test_the_fitting_params_rule_reads_the_table_and_names_the_family(monkeypatch: pytest.MonkeyPatch) -> None:
    gev = _distributions.FAMILIES[Distribution.gev]
    monkeypatch.setitem(_distributions.FAMILIES, Distribution.gev, dataclasses.replace(gev, keys=()))

    with pytest.raises(InvalidArgumentError, match="The gev distribution has no fitting parameters"):
        compute._validate_empirical_fitting_params(Distribution.gev, {"loc": np.zeros(12)})


def test_every_family_has_fitting_keys_or_keeps_its_sample() -> None:
    """The all-missing early return sits after the sample branch, so no entry may be neither."""
    assert all(entry.keys or entry.keeps_sample for entry in _distributions.FAMILIES.values())


def test_the_poor_fit_warning_names_the_family_it_is_given() -> None:
    with pytest.warns(GoodnessOfFitWarning) as recorded:
        compute._warn_poor_fit([(3, 0.01)], "Some Family", "some_family", 12)

    warning = recorded[0].message
    assert isinstance(warning, GoodnessOfFitWarning)
    assert str(warning).startswith("Some Family distribution shows poor goodness-of-fit for 1 of 12 time steps")
    assert warning.distribution_name == "some_family"


@pytest.mark.parametrize("spatial", [False, True], ids=["scalar", "spatial"])
@pytest.mark.parametrize(
    ("fit", "label", "name"),
    [(compute.gamma_parameters, "Gamma", "gamma"), (compute.pearson_parameters, "Pearson Type III", "pearson3")],
    ids=["gamma", "pearson"],
)
def test_each_fit_warns_poor_goodness_of_fit_under_its_own_family_name(
    fit: object, label: str, name: str, spatial: bool
) -> None:
    # two separated clusters fit neither continuous family
    values = np.full((60, 12), np.nan)
    values[:, :1] = np.repeat([0.1, 100.0], 30)[:, None]
    if spatial:
        values = np.stack([values, values], axis=-1)

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", GoodnessOfFitWarning)
        fit(values, 1981, 1981, 2040, compute.Periodicity.monthly)  # type: ignore[operator]

    (warning,) = (record.message for record in recorded if record.category is GoodnessOfFitWarning)
    assert isinstance(warning, GoodnessOfFitWarning)
    assert str(warning).startswith(f"{label} distribution shows poor goodness-of-fit")
    assert warning.distribution_name == name


def test_a_pooled_window_never_reaches_the_native_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Rust kernel ranks each step against itself, so it would drop the window; pooling stays in Python."""
    rng = np.random.default_rng(1832)
    calibration, values = rng.normal(size=(12, 8784)), rng.normal(size=(3, 8784))
    monkeypatch.setattr(compute, "_native", None)
    with conftest.native_errstate({"empirical_transform"}):
        expected = empirical_family.rank(values, calibration, "probability", pool_window_days=3)
    recorder = conftest.NativeRecorder(conftest.import_native())
    monkeypatch.setattr(compute, "_native", recorder)

    with conftest.native_errstate({"empirical_transform"}):
        pooled = empirical_family.rank(values, calibration, "probability", pool_window_days=3)
        assert recorder.calls == set()
        # the same call without a window does go native, so the silence above is the shortcut and not a closed gate
        unpooled = empirical_family.rank(values, calibration, "probability")

    assert recorder.calls == {"empirical_transform"}
    np.testing.assert_array_equal(pooled, expected)
    assert not np.array_equal(pooled, unpooled, equal_nan=True)


@pytest.mark.parametrize(
    "distribution",
    [member for member in _BUILDING_FAMILIES if member is not Distribution.empirical],
    ids=lambda member: member.value,
)
def test_fit_and_standardize_rejects_an_hourly_series_for_every_other_family_first(distribution: Distribution) -> None:
    hourly = np.random.default_rng(1832).uniform(0.1, 0.9, (12, 8784))

    # the reversed Calibration Period is an error of its own, so this also pins which rule is checked first
    with pytest.raises(
        InvalidArgumentError, match="Hourly periodicity supports only the empirical distribution"
    ) as caught:
        compute.fit_and_standardize(hourly, distribution, 2000, 2009, 2000, compute.Periodicity.hourly)

    assert caught.value.argument_name == "distribution"
    assert caught.value.argument_value == str(distribution)
    assert caught.value.valid_values == "Distribution.empirical"


@pytest.mark.parametrize(
    ("distribution", "params", "message"),
    [
        (Distribution.gamma, {"prob_zero": np.full(12, 1.5)}, "'prob_zero' must lie in"),
        (Distribution.pearson, {"loc": np.zeros(12)}, "At least one but not all of the Pearson Type III"),
        (Distribution.loglogistic, {"loc": np.zeros(12)}, "At least one but not all of the log-logistic"),
        (Distribution.gev, {"loc": np.zeros(12)}, "At least one but not all of the gev"),
        (Distribution.beta, {"alpha": np.full(12, -1.0)}, "'alpha' must be finite and positive"),
    ],
    ids=lambda value: value.value if isinstance(value, Distribution) else "",
)
def test_an_all_missing_input_still_rejects_an_invalid_supplied_set(
    distribution: Distribution, params: dict[str, np.ndarray], message: str
) -> None:
    """An argument error must not depend on whether the values carry any data."""
    values = np.full((40, 12), np.nan)

    with pytest.raises(ValueError, match=message):
        compute.fit_and_standardize(
            values, distribution, 1981, 1981, 2010, compute.Periodicity.monthly, fitting_params=params
        )


# ---------------------------------------------------------------------------
# SPAI's families: normal, Student's t location-scale, and Pearson Type III's continuous fit (#1834)
# ---------------------------------------------------------------------------


def test_the_spai_members_have_entries_with_their_parameter_keys() -> None:
    """SPAI reads each key tuple from the table, in the order its supplied sets and fits have always used."""
    expected = {
        Distribution.t_location_scale: ("df", "loc", "scale"),
        Distribution.pearson: ("loc", "scale", "skew"),
        Distribution.normal: ("loc", "scale"),
    }
    assert {member: _distributions.FAMILIES[member].continuous_keys for member in expected} == expected
    for member in (Distribution.t_location_scale, Distribution.normal):
        entry = _distributions.FAMILIES[member]
        assert (entry.keys, entry.masses) == (expected[member], ())


@pytest.mark.parametrize("distribution", list(_distributions.FAMILIES), ids=lambda member: member.value)
def test_the_continuous_keys_are_the_keys_without_their_masses(distribution: Distribution) -> None:
    entry = _distributions.FAMILIES[distribution]
    assert entry.continuous_keys == tuple(key for key in entry.keys if key not in entry.masses)
    assert len(entry.continuous_keys) == entry.continuous_parameter_count


def test_only_the_spai_only_members_build_no_fit() -> None:
    """Normal and t hold math but no validate, resolve or transform, so ``family`` rejects them as it always has."""
    assert {member for member, entry in _distributions.FAMILIES.items() if not entry.builds_fit} == set(_SPAI_ONLY)
    for member in _SPAI_ONLY:
        entry = _distributions.FAMILIES[member]
        for function in (entry.validate, entry.resolve, entry.transform):
            with pytest.raises(ValueError, match="builds no fit"):
                function(None, None, None, None, None, None)


def test_the_compute_keys_leave_out_the_members_that_build_no_fit() -> None:
    """``df`` and the normal and t keys are not ``fitting_params`` keys of any compute surface."""
    assert set(compute._PARAMETER_KEYS) == {
        member.value for member in _BUILDING_FAMILIES if member.value != "empirical"
    }
    assert "df" not in {key for keys in compute._PARAMETER_KEYS.values() for key in keys}


def test_only_the_spai_families_set_fit_columns() -> None:
    expected = {
        Distribution.t_location_scale: t_family.fit_columns,
        Distribution.pearson: pearson_family.fit_columns,
        Distribution.normal: normal_family.fit_columns,
    }
    actual = {member: entry.fit_columns for member, entry in _distributions.FAMILIES.items() if entry.fit_columns}
    assert actual == expected


def test_the_spai_entries_hold_their_modules_math() -> None:
    for member, module in ((Distribution.normal, normal_family), (Distribution.t_location_scale, t_family)):
        entry = _distributions.FAMILIES[member]
        assert (entry.cdf, entry.logpdf) == (module.cdf, module.logpdf)
        assert (entry.ppf, entry.usable) == (None, None)


_STANDARD_SCORES = np.array([-6.0, -2.5, -0.3, 0.0, 0.7, 2.0, 9.0, np.nan])


def test_the_normal_cdf_is_the_complementary_error_function_form() -> None:
    x = 4.0 + 3.0 * _STANDARD_SCORES
    result = normal_family.cdf(x, {"loc": 4.0, "scale": 3.0})

    np.testing.assert_allclose(result, 0.5 * scipy.special.erfc(-_STANDARD_SCORES / np.sqrt(2.0)), rtol=1e-13, atol=0)


@pytest.mark.parametrize("df", [0.5, 3.0, 40.0])
def test_the_t_cdf_is_the_student_t_distribution_function_of_the_standardized_value(df: float) -> None:
    x = -2.0 + 5.0 * _STANDARD_SCORES
    result = t_family.cdf(x, {"df": df, "loc": -2.0, "scale": 5.0})

    np.testing.assert_allclose(result, scipy.special.stdtr(df, _STANDARD_SCORES), rtol=1e-13, atol=0)


def test_the_spai_cdfs_broadcast_per_cell_parameters_over_the_block() -> None:
    """SPAI hands the CDFs a (years, periods, cells) block with one parameter per cell."""
    block = np.random.default_rng(1834).normal(size=(5, 12, 3))
    loc, scale, df = np.array([0.0, 1.0, -1.0]), np.array([1.0, 2.0, 0.5]), np.array([2.0, 5.0, 30.0])

    normal = normal_family.cdf(block, {"loc": loc, "scale": scale})
    student = t_family.cdf(block, {"df": df, "loc": loc, "scale": scale})

    for cell in range(3):
        z = (block[..., cell] - loc[cell]) / scale[cell]
        np.testing.assert_allclose(normal[..., cell], 0.5 * scipy.special.erfc(-z / np.sqrt(2.0)), rtol=1e-13, atol=0)
        np.testing.assert_allclose(student[..., cell], scipy.special.stdtr(df[cell], z), rtol=1e-13, atol=0)


def test_the_normal_logpdf_is_the_gaussian_log_density() -> None:
    x = 4.0 + 3.0 * _STANDARD_SCORES
    result = normal_family.logpdf(x, {"loc": 4.0, "scale": 3.0})

    expected = -0.5 * _STANDARD_SCORES**2 - np.log(3.0) - 0.5 * np.log(2.0 * np.pi)
    np.testing.assert_allclose(result, expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize("df", [0.5, 3.0, 40.0])
def test_the_t_logpdf_is_the_student_t_log_density(df: float) -> None:
    x = -2.0 + 5.0 * _STANDARD_SCORES
    result = t_family.logpdf(x, {"df": df, "loc": -2.0, "scale": 5.0})

    expected = (
        scipy.special.gammaln((df + 1.0) / 2.0)
        - scipy.special.gammaln(df / 2.0)
        - 0.5 * np.log(df * np.pi)
        - np.log(5.0)
        - (df + 1.0) / 2.0 * np.log1p(_STANDARD_SCORES**2 / df)
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=0)


def test_the_normal_fit_is_the_maximum_likelihood_mean_and_spread_of_each_column() -> None:
    pooled = np.array([[1.0, 10.0], [2.0, np.nan], [6.0, 14.0], [np.nan, 12.0]])

    fitted = normal_family.fit_columns(pooled)

    assert set(fitted) == {"loc", "scale"}
    np.testing.assert_allclose(fitted["loc"], np.nanmean(pooled, axis=0), rtol=1e-15, atol=0)
    np.testing.assert_allclose(fitted["scale"], np.nanstd(pooled, axis=0), rtol=1e-14, atol=0)


def test_the_pearson_fit_falls_back_to_the_normal_fit_with_zero_skew(caplog: pytest.LogCaptureFixture) -> None:
    """A constant column has no L-scale, so it takes the normal fit and zero skew; a skewed column keeps its own."""
    rng = np.random.default_rng(1834)
    pooled = np.stack([rng.gamma(2.0, 3.0, 40) - 5.0, np.full(40, 2.0)], axis=1)
    caplog.set_level(logging.WARNING)

    fitted = pearson_family.fit_columns(np.asfortranarray(pooled))

    assert set(fitted) == {"loc", "scale", "skew"}
    assert (fitted["loc"][1], fitted["scale"][1], fitted["skew"][1]) == (2.0, 0.0, 0.0)
    assert fitted["skew"][0] != 0.0
    assert fitted["scale"][0] != pooled[:, 0].std()  # the skewed column keeps its L-moment fit, not the normal one
    events = [
        record
        for record in caplog.records
        if isinstance(record.msg, dict) and record.msg["event"] == "distribution_fallback"
    ]
    assert len(events) == 1
    assert events[0].levelno == logging.WARNING
    assert (events[0].msg["failure_count"], events[0].msg["total_count"]) == (1, 2)


@pytest.mark.parametrize(
    "parameters",
    [{"loc": np.nan, "scale": 1.0}, {"loc": 0.0, "scale": np.nan}, {"loc": np.full(3, np.nan), "scale": 1.0}],
)
def test_the_normal_cdf_is_nan_where_a_parameter_is(parameters: dict[str, object]) -> None:
    """SPAI scores a cell whose fit is missing through this CDF and relies on the NaN."""
    assert np.isnan(normal_family.cdf(np.array([-1.0, 0.0, 2.0]), parameters)).all()


@pytest.mark.parametrize(
    "parameters",
    [
        {"df": np.nan, "loc": 0.0, "scale": 1.0},
        {"df": 5.0, "loc": np.nan, "scale": 1.0},
        {"df": 5.0, "loc": 0.0, "scale": np.nan},
    ],
)
def test_the_t_cdf_is_nan_where_a_parameter_is(parameters: dict[str, object]) -> None:
    assert np.isnan(t_family.cdf(np.array([-1.0, 0.0, 2.0]), parameters)).all()


def test_the_t_fit_reports_only_the_columns_the_iteration_cap_stopped(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A uniform column converges within ten iterations and a Student's t(3) column does not: only that one is counted."""
    rng = np.random.default_rng(0)
    pooled = np.asfortranarray(np.stack([rng.standard_t(3, 200), rng.uniform(-1.0, 1.0, 200)], axis=1))
    converged = t_family.fit_columns(pooled[:, [1]])
    monkeypatch.setattr(t_family, "_T_FIT_MAX_ITERATIONS", 10)
    caplog.set_level(logging.WARNING)

    capped = t_family.fit_columns(pooled)

    events = [
        record
        for record in caplog.records
        if isinstance(record.msg, dict) and record.msg["event"] == "fit_not_converged"
    ]
    assert len(events) == 1
    assert events[0].levelno == logging.WARNING
    assert (events[0].msg["failure_count"], events[0].msg["total_count"]) == (1, 2)
    assert (events[0].msg["reason"], events[0].msg["context"]) == ("iteration cap", "SPAI computation")
    # a column that converged keeps the parameters it would have had alone, whatever its neighbours do
    for key in ("df", "loc", "scale"):
        assert capped[key][1] == converged[key][0]
