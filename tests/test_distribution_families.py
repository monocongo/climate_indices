"""Tests for the private distribution family table (#1832)."""

import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import scipy.stats

from climate_indices import _distributions, _native_backend, compute
from climate_indices._distributions import _mixture, _scale
from climate_indices.vocabulary import Distribution


@pytest.mark.parametrize("member", [Distribution.normal, Distribution.t_location_scale])
def test_a_family_without_a_table_entry_cannot_build_a_fit(member: Distribution) -> None:
    """A SPAI-only member used to fall through to the log-logistic transform instead of failing."""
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


@pytest.mark.parametrize("malformed", ["gamma", object(), [], Distribution.normal])
def test_the_table_rejects_a_malformed_or_unlisted_distribution(malformed: object) -> None:
    """A string, an unhashable value and a member with no entry all get the documented ValueError."""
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


@pytest.mark.parametrize("inverse_normal", ["native", "scipy", "ndtri"])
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

    for flag in ("native", "scipy"):
        _scale.to_output_scale(probabilities, "bounded", inverse_normal=flag)
        _scale.to_output_scale(probabilities, "normal", inverse_normal=flag)

    np.testing.assert_array_equal(probabilities, _PROBABILITIES)


def test_bounded_keeps_the_input_dtype() -> None:
    float32 = _PROBABILITIES.astype(np.float32)

    assert _scale.to_output_scale(float32, "bounded", inverse_normal="scipy").dtype == np.float32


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


def test_the_scipy_flag_never_reads_the_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_native_backend, "policy_allows", lambda: True)
    native = _FakeNative()

    _scale.to_output_scale(_PROBABILITIES.copy(), "normal", inverse_normal="scipy", native=native)

    assert native.calls == 0


def test_a_failed_inverse_normal_becomes_the_familys_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_probabilities: np.ndarray) -> np.ndarray:
        raise FloatingPointError("overflow")

    monkeypatch.setattr(scipy.stats.norm, "ppf", fail)

    probabilities = _PROBABILITIES.copy()
    with pytest.raises(FloatingPointError, match="overflow"):
        _scale.to_output_scale(probabilities, "normal", inverse_normal="scipy")
    probabilities = _PROBABILITIES.copy()
    with pytest.raises(KeyError, match="family error") as caught:
        _scale.to_output_scale(
            probabilities,
            "normal",
            inverse_normal="scipy",
            on_error=lambda error: KeyError("family error"),
        )
    assert isinstance(caught.value.__cause__, FloatingPointError)
    # a scale that needs no inverse normal cannot fail in it
    np.testing.assert_array_equal(
        _scale.to_output_scale(_PROBABILITIES.copy(), "probability", inverse_normal="scipy", on_error=None),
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

    monkeypatch.setattr(compute, "_empirical_fit", kernel)
    fitted = types.SimpleNamespace(pool_window_days=5, scale=3)
    values, sample = np.arange(4.0), np.arange(8.0)

    empirical = _distributions.family(Distribution.empirical)

    result = empirical.transform(fitted, values, {}, sample, "bounded", "classic")

    assert result is values
    assert seen == {"output_scale": "bounded", "pool_window_days": 5, "scale": 3}
    with pytest.raises(ValueError, match="requires a Calibration Period sample"):
        empirical.transform(fitted, values, {}, None, "normal", "classic")
