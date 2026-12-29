"""Parity of the Rust Pearson Type III and generalized logistic kernels with Python.

The companion of ``test_native_parity.py`` for the L-moment distributions: SPI with
Pearson Type III, and SPEI with Pearson Type III or the log-logistic (GLO). Each case
runs once through the Rust kernels, proved by the recorder, and once through the
pure-Python reference, at ``rtol = atol = 1e-10`` with matching NaN positions. The one
exception is two daily 30-day SPI values near the fitted support bound, compared at
``atol=1e-9``.

Skipped when the extension is not built, unless ``CLIMATE_INDICES_REQUIRE_NATIVE=1``
is set, as in CI's native legs (see ``test_native_parity.py``).
"""

import json
import logging
import warnings
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import scipy.optimize
import scipy.special
import scipy.stats
import xarray as xr

from climate_indices import _distributions, compute, lmoments, suitability
from climate_indices.drought import indices
from tests import conftest
from tests.test_native_parity import _DATA_START, ATOL, RTOL, _assert_parity, _Recorder, _rust_and_python, _with_zeros

native = conftest.import_native()

_PEARSON_SPATIAL = {"pearson_parameters", "pearson_cdf", "norm_ppf"}
_PEARSON = _PEARSON_SPATIAL | {"pearson_ks_statistics"}
_GLO = {"loglogistic_parameters", "loglogistic_cdf", "norm_ppf"}
_KERNELS = {indices.Distribution.pearson: _PEARSON, indices.Distribution.loglogistic: _GLO}
_MONTHLY = compute.Periodicity.monthly


def _spi_pearson(values: np.ndarray, scale: int, start: int, end: int, **kwargs):
    periodicity = kwargs.pop("periodicity", _MONTHLY)
    data_start = kwargs.pop("data_start", _DATA_START)
    return lambda: indices.spi(
        values, scale, indices.Distribution.pearson, data_start, start, end, periodicity, **kwargs
    )


def _spei(precips, pet, scale, distribution, **kwargs):
    return lambda: indices.spei(precips, pet, scale, distribution, _MONTHLY, _DATA_START, 1981, 2010, **kwargs)


# --- Pearson Type III fit ------------------------------------------------------------


@pytest.mark.parametrize(
    ("unit", "top", "lowest", "highest"),
    [
        # a ramp of 1 to 40, times ``unit``, with ``top`` added to its largest value
        (1.0, 1.36667e-6, 0.0, 1e-8),  # normal limit
        (1.0, 5.46667e-6, 1e-8, 3e-8),  # just past it
        (1.0, 2.81673, 0.0101, 0.0103),  # large-shape expansion
        (1.0, 2.90045, 0.0104, 0.0106),  # incomplete-beta root at a shape near 960
        (1.0, 3.31984, 0.011, 0.013),
        (1.0, 136.462, 0.3328, 0.333333333),  # either side of the rational start switch
        (1.0, 136.708, 0.333333333, 0.3338),
        (1.0, 2460.0, 0.89, 0.91),
        (1e-9, 2.706e-5, 0.989, 0.991),
        (1e-9, 2.70354e-4, 0.998989, 0.998991),  # the root side of the series switch at 0.999
        (1e-9, 2.7306e-4, 0.9989, 0.9991),  # at the switch, where the branch depends on rounding
        (1e-9, 2.75821e-4, 0.999009, 0.999011),  # the series side of the switch
        (1e-9, 2.73306e-3, 0.99989, 0.99991),
        (1e-9, 1.36664e-2, 0.999979, 0.999981),
        (1e-9, 0.248485, 0.9999988, 0.999999),
        (1e-9, 13.6667, 0.99999997, 0.99999999),
        (1e-9, 19.243652116094836, 0.99999998, 1.0 - 1e-8),
        (1e-9, 1e6, 1.0 - 1e-8, 1.0),
    ],
)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_pearson_parameters_across_the_shape_branches(unit, top, lowest, highest, sign):
    sample = np.arange(1.0, 41.0) * unit
    sample[-1] += top
    block = sign * sample[:, None]
    assert lowest < abs(lmoments.samlmu(block)[2, 0]) <= highest

    _, locs, scales, skews, valid = native.pearson_parameters(block)
    *expected, expected_valid = lmoments.fit_spatial(block)

    assert np.asarray(valid).all()
    np.testing.assert_array_equal(valid, expected_valid)
    for actual, wanted in zip((locs, scales, skews), expected, strict=True):
        _assert_parity(np.asarray(actual), wanted)
    # some of these scales are far below 1, where the absolute tolerance above would decide
    np.testing.assert_allclose(np.asarray(scales), expected[1], rtol=RTOL, atol=0.0)


# --- SPI with Pearson Type III -------------------------------------------------------


@pytest.mark.parametrize("scale", [1, 3, 6, 12])
def test_spi_pearson_monthly_reference_series(monkeypatch, precips_mm_monthly, scale):
    rust, python, calls = _rust_and_python(monkeypatch, _spi_pearson(precips_mm_monthly, scale, 1981, 2010))
    assert calls == _PEARSON
    _assert_parity(rust, python)
    assert np.isnan(rust[: scale - 1]).all()


def test_spi_pearson_matches_the_committed_fixture(
    monkeypatch,
    precips_mm_monthly,
    data_year_start_monthly,
    calibration_year_start_monthly,
    calibration_year_end_monthly,
    spi_6_month_pearson3,
):
    run = _spi_pearson(
        precips_mm_monthly.flatten(),
        6,
        calibration_year_start_monthly,
        calibration_year_end_monthly,
        data_start=data_year_start_monthly,
    )
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == _PEARSON
    _assert_parity(rust, python)
    # the same tolerance tests/test_indices.py holds the Python path to
    np.testing.assert_allclose(rust, spi_6_month_pearson3, atol=0.01, equal_nan=True)


@pytest.mark.parametrize("zero_handling", ["classic", "center_of_mass", "mean_zero"])
@pytest.mark.parametrize("output_scale", ["normal", "probability", "bounded"])
def test_spi_pearson_zeros_zero_handling_and_output_scales(
    monkeypatch, precips_mm_monthly, zero_handling, output_scale
):
    dry = _with_zeros(precips_mm_monthly, 0.25, seed=11)
    run = _spi_pearson(dry, 3, 1981, 2010, zero_handling=zero_handling, output_scale=output_scale)
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == (_PEARSON if output_scale == "normal" else _PEARSON - {"norm_ppf"})
    _assert_parity(rust, python)


def test_spi_pearson_trace_values(monkeypatch, precips_mm_monthly):
    """A value below 0.0005 is a trace value when the step has no zero mass."""
    traced = precips_mm_monthly.copy()
    rng = np.random.default_rng(12)
    traced[rng.random(traced.shape) < 0.08] = 0.0003
    rust, python, calls = _rust_and_python(monkeypatch, _spi_pearson(traced, 1, 1981, 2010))
    assert calls == _PEARSON
    _assert_parity(rust, python)


def test_spi_pearson_with_missing_values(monkeypatch, precips_mm_monthly):
    gappy = precips_mm_monthly.copy().flatten()
    gappy[np.random.default_rng(13).random(gappy.size) < 0.15] = np.nan
    gappy[:30] = np.nan
    rust, python, calls = _rust_and_python(monkeypatch, _spi_pearson(gappy, 6, 1981, 2010))
    assert calls == _PEARSON
    _assert_parity(rust, python)


def test_spi_pearson_fewer_than_four_non_zero_values_in_one_month(monkeypatch, precips_mm_monthly):
    """One calendar month with three non-zero calibration values fails its fit on both paths."""
    sparse = precips_mm_monthly.copy()
    sparse[:, 6] = 0.0
    sparse[[90, 95, 100], 6] = [12.0, 30.0, 8.0]
    rust, python, calls = _rust_and_python(monkeypatch, _spi_pearson(sparse, 1, 1981, 2010))
    assert calls == _PEARSON
    _assert_parity(rust, python)


@pytest.mark.parametrize("scale", [1, 30])
def test_spi_pearson_daily_series(
    monkeypatch,
    precips_mm_daily,
    data_year_start_daily,
    calibration_year_start_daily,
    calibration_year_end_daily,
    scale,
):
    run = _spi_pearson(
        precips_mm_daily,
        scale,
        calibration_year_start_daily,
        calibration_year_end_daily,
        periodicity=compute.Periodicity.daily,
        data_start=data_year_start_daily,
    )
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == _PEARSON
    if scale == 30:
        # Day 68 of years 0 and 15 holds a total 2.4e-6 above the fitted lower bound of its
        # calendar column (gamma shape 0.13), where the CDF is so steep that one ulp of
        # skew moves the SPI by 1e-10. The two paths' skews agree to about 4e-15, relative.
        # The fixture holds 20 years of 366 days, so year 15 starts at 15 * 366.
        at_bound = [68, 15 * 366 + 68]
        np.testing.assert_allclose(rust[at_bound], python[at_bound], rtol=0.0, atol=1e-9)
        rust, python = np.delete(rust, at_bound), np.delete(python, at_bound)
    _assert_parity(rust, python)


@pytest.mark.parametrize("scale", [1, 6, 12])
def test_ncei_precipitation_runs_on_the_rust_kernels(monkeypatch, scale):
    """The NCEI characterization's inputs, which only reach Rust under ``np.errstate(all="ignore")``.

    ``test_ncei_spi_reference.py`` runs under the default NumPy error policy, so it exercises the
    Python path; this runs real division precipitation through both paths and holds the Rust one
    to the same ceiling against NOAA's SPI.
    """
    fixtures = Path(__file__).parent / "fixture"
    divisions = json.loads((fixtures / "nclimdiv" / "divisions.json").read_text(encoding="utf-8"))[:8]
    precips = [np.load(fixtures / "palmer" / division / "precips.npy") for division in divisions]
    run = lambda: np.stack(  # noqa: E731
        [indices.spi(p, scale, indices.Distribution.pearson, 1895, 1895, 2022, _MONTHLY) for p in precips]
    )
    rust, python, calls = _rust_and_python(monkeypatch, run)
    # a fallback to gamma would add the gamma kernels
    assert calls == _PEARSON
    _assert_parity(rust, python)

    reference = np.load(fixtures / "ncei_spi" / f"sp{scale:02d}.npy")[:8].astype(np.float64)
    provenance = json.loads((fixtures / "ncei_spi" / "provenance.json").read_text(encoding="utf-8"))
    ceiling = provenance["validation_tolerance"][f"sp{scale:02d}_max"]
    both = ~np.isnan(reference) & ~np.isnan(rust)
    assert both.sum() > 0.9 * rust.size
    assert np.abs(rust[both] - reference[both]).max() < ceiling


@pytest.mark.parametrize("fraction", [0.2, 0.6])
def test_pearson_parameters_match_the_python_fit(monkeypatch, precips_mm_monthly, fraction):
    dry = _with_zeros(precips_mm_monthly, fraction, seed=14)
    run = lambda: np.stack(  # noqa: E731
        compute.pearson_parameters(dry, _DATA_START, 1981, 2010, _MONTHLY)
    )
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"pearson_parameters", "pearson_ks_statistics"}
    _assert_parity(rust, python)


@pytest.mark.parametrize("spatial", [False, True])
def test_pearson_nonzero_component_matches_closed_form(monkeypatch: pytest.MonkeyPatch, spatial: bool) -> None:
    sample = np.array([0, -0.0, np.nan, 1, 2, 3, 4, 5, 6, 7], dtype=float)
    values = np.tile(sample[:, None], (1, 12))
    if spatial:
        values = np.repeat(values[..., None], 2, axis=-1)

    def run() -> np.ndarray:
        return np.stack(compute.pearson_parameters(values, 2000, 2000, 2009, _MONTHLY))

    rust, python, calls = _rust_and_python(monkeypatch, run)
    # the goodness-of-fit check of a grid scores through the family's CDF
    assert calls == {"pearson_parameters", "pearson_cdf" if spatial else "pearson_ks_statistics"}
    _assert_parity(rust, python)
    for result, expected in zip(rust, (2 / 9, 4.0, 4 / 3 * np.sqrt(np.pi), 0.0), strict=True):
        # The seven-point symmetric sample has exact L-moments; allow f64 roundoff.
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_pearson_parameters_daily(monkeypatch, precips_mm_daily, data_year_start_daily):
    run = lambda: np.stack(  # noqa: E731
        compute.pearson_parameters(
            precips_mm_daily,
            data_year_start_daily,
            data_year_start_daily,
            data_year_start_daily + 14,
            compute.Periodicity.daily,
        )
    )
    rust, python, calls = _rust_and_python(monkeypatch, run)
    # some days fit poorly, and their exact goodness-of-fit test scores through the family's CDF
    assert calls == {"pearson_parameters", "pearson_ks_statistics", "pearson_cdf"}
    _assert_parity(rust, python)


@pytest.mark.parametrize("dry_months", range(13))
def test_the_gamma_fallback_fires_on_the_same_inputs(monkeypatch, precips_mm_monthly, dry_months, caplog):
    """The Pearson fit is lost, and the block refitted with gamma, for the same blocks on both paths.

    The first ``dry_months`` calendar months are dry through the calibration years 1981-2010 (rows
    86-115) and wet elsewhere, so their Pearson fit fails and their wet values are lost. Whether the
    lost fraction crosses the fallback threshold flips between seven and eight such months.
    """
    block = precips_mm_monthly.copy()
    block[86:116, :dry_months] = 0.0

    caplog.set_level(logging.WARNING)

    def run() -> tuple[bool, np.ndarray]:
        caplog.clear()
        standardized = compute.fit_and_standardize(
            block.copy(),
            indices.Distribution.pearson,
            _DATA_START,
            1981,
            2010,
            _MONTHLY,
            fallback_to_gamma=True,
        )
        events = [
            record.msg
            for record in caplog.records
            if isinstance(record.msg, dict) and record.msg.get("event") == "distribution_fallback"
        ]
        assert len(events) <= 1
        return bool(events), standardized

    recorder = _Recorder(native)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        monkeypatch.setattr(compute, "_native", recorder)
        rust_used, rust = run()
        monkeypatch.setattr(compute, "_native", None)
        python_used, python = run()
    assert rust_used is python_used
    assert python_used is (dry_months >= 8)
    assert {"pearson_parameters", "pearson_cdf"} <= recorder.calls
    # the gamma refit's transform runs on the Rust kernel (its fit stays Python for a column
    # with no positive value, as in RUST-002)
    assert ("gamma_probabilities" in recorder.calls) is python_used
    _assert_parity(rust, python)


# --- SPEI ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("distribution", "kernels"),
    [(indices.Distribution.pearson, _PEARSON), (indices.Distribution.loglogistic, _GLO)],
    ids=["pearson", "loglogistic"],
)
@pytest.mark.parametrize("scale", [1, 3, 6, 12, 24])
def test_spei_at_several_scales(monkeypatch, precips_mm_monthly, pet_thornthwaite_mm, distribution, kernels, scale):
    run = _spei(precips_mm_monthly, pet_thornthwaite_mm, scale, distribution)
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == kernels
    _assert_parity(rust, python)


@pytest.mark.parametrize("distribution", [indices.Distribution.pearson, indices.Distribution.loglogistic])
@pytest.mark.parametrize("output_scale", ["probability", "bounded"])
def test_spei_output_scales(monkeypatch, precips_mm_monthly, pet_thornthwaite_mm, distribution, output_scale):
    run = _spei(precips_mm_monthly, pet_thornthwaite_mm, 3, distribution, output_scale=output_scale)
    rust, python, calls = _rust_and_python(monkeypatch, run)
    # the probability and bounded scales stop before the inverse normal
    assert calls == _KERNELS[distribution] - {"norm_ppf"}
    _assert_parity(rust, python)


def test_spei_loglogistic_with_zero_precipitation(
    monkeypatch, precips_mm_monthly, pet_thornthwaite_mm, data_year_start_monthly, data_year_end_monthly
):
    """SPEI keeps zeros as ordinary values in its GLO fit, so a dry series is parity-tested too."""
    dry = _with_zeros(precips_mm_monthly, 0.3, seed=16)
    run = lambda: indices.spei(  # noqa: E731
        dry,
        pet_thornthwaite_mm,
        3,
        indices.Distribution.loglogistic,
        _MONTHLY,
        data_year_start_monthly,
        data_year_start_monthly,
        data_year_end_monthly,
    )
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == _GLO
    _assert_parity(rust, python)


def test_spei_pearson_with_negative_skew(monkeypatch, precips_mm_monthly):
    """PET above precipitation by a gamma amount leaves a negatively skewed water balance."""
    gamma_excess = np.random.default_rng(17).gamma(2.0, 20.0, precips_mm_monthly.shape)
    pet = precips_mm_monthly + gamma_excess
    skews = compute.pearson_parameters(precips_mm_monthly - pet + 1000.0, _DATA_START, 1981, 2010, _MONTHLY)[3]
    assert (skews < 0).all()
    rust, python, calls = _rust_and_python(monkeypatch, _spei(precips_mm_monthly, pet, 1, indices.Distribution.pearson))
    assert calls == _PEARSON
    _assert_parity(rust, python)


# --- the transforms with caller-supplied parameters ----------------------------------


def test_pearson_support_limits_with_negative_and_positive_skew(monkeypatch):
    """Values beyond the lower (positive skew) or upper (negative skew) limit take the sentinels."""
    values = np.tile(np.linspace(-20.0, 150.0, 12), (30, 1))
    skews = np.array([-1.0, -0.4, 1.0, 0.4, 0.0, 2e-5, -2e-5, 1e-5, 1.5, -1.5, 0.05, -0.05])
    run = lambda: compute.transform_fitted_pearson(  # noqa: E731
        values,
        _DATA_START,
        _DATA_START,
        _DATA_START + 29,
        _MONTHLY,
        np.zeros(12),
        np.full(12, 40.0),
        np.full(12, 25.0),
        skews,
    )
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"pearson_cdf", "norm_ppf"}
    _assert_parity(rust, python)
    # both limits are exercised: the sentinels 0.0005 and 0.9995 map to the same z-scores
    assert np.isclose(python, scipy.stats.norm.ppf(0.0005)).any()
    assert np.isclose(python, scipy.stats.norm.ppf(0.9995)).any()


def test_invalid_pearson_parameters_give_the_same_missing_values(monkeypatch):
    values = np.tile(np.linspace(1.0, 100.0, 12), (30, 1))
    run = lambda: compute.transform_fitted_pearson(  # noqa: E731
        values,
        _DATA_START,
        _DATA_START,
        _DATA_START + 29,
        _MONTHLY,
        np.zeros(12),
        np.zeros(12),
        np.zeros(12),
        np.zeros(12),
    )
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"pearson_cdf"}
    _assert_parity(rust, python)


@pytest.mark.parametrize("shape", [-0.6, -0.2, 0.0, -1e-6, 5e-7, 1e-6, 0.3, 0.9, float("nan")])
def test_loglogistic_cdf_beyond_its_support(monkeypatch, shape):
    # ±1e-6 sit on the inclusive small-shape switch that the kernel and NumPy share
    """A finite value past the support maps to probability 0 or 1; invalid parameters to NaN."""
    values = np.tile(np.linspace(-200.0, 400.0, 12), (30, 1))
    run = lambda: compute.transform_fitted_loglogistic(  # noqa: E731
        values,
        _DATA_START,
        _DATA_START,
        _DATA_START + 29,
        _MONTHLY,
        np.full(12, 50.0),
        np.full(12, 20.0),
        np.full(12, shape),
    )
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"loglogistic_cdf", "norm_ppf"}
    _assert_parity(rust, python)


def _supplied_glo_parameters(values: np.ndarray) -> list[np.ndarray]:
    with np.errstate(all="ignore"):
        return [np.array(a) for a in compute.loglogistic_parameters(values, _DATA_START, 1981, 2010, _MONTHLY)]


@pytest.mark.parametrize(
    "wrap",
    [
        pytest.param(lambda a: np.ma.masked_array(a, mask=np.arange(a.size) == 3), id="masked"),
        pytest.param(lambda a: xr.DataArray(a, dims=["period"]), id="dataarray"),
    ],
)
def test_array_subclass_parameters_keep_the_python_cdf(monkeypatch, precips_mm_monthly, wrap):
    """A mask or labels mean something to the NumPy path; a bare buffer would drop them."""
    parameters = [wrap(a) for a in _supplied_glo_parameters(precips_mm_monthly)]

    def run():
        try:
            return compute.transform_fitted_loglogistic(
                precips_mm_monthly, _DATA_START, 1981, 2010, _MONTHLY, *parameters
            )
        except ValueError as error:  # a DataArray fails inside xarray on the Python path
            return type(error)

    recorder = _Recorder(native)
    with np.errstate(all="ignore"):
        monkeypatch.setattr(compute, "_native", recorder)
        rust = run()
        monkeypatch.setattr(compute, "_native", None)
        python = run()
    assert "loglogistic_cdf" not in recorder.calls
    if isinstance(python, type):
        assert rust is python
    else:
        _assert_parity(np.asarray(rust), np.asarray(python))


def test_zero_dimensional_values_and_oversized_parameters_keep_the_python_cdf(monkeypatch):
    """Shapes only the private fit takes: both paths must give the same result or error."""
    cases = {
        "scalar": (np.array(5.0), np.array(50.0), np.array(20.0), np.array(0.2)),
        "oversized": (np.ones((20, 12)), np.ones((3, 20, 12)), np.ones((3, 20, 12)), np.full((3, 20, 12), 0.2)),
        "mismatched": (np.ones((20, 12)), np.ones((1, 24)), np.ones((1, 24)), np.full((1, 24), 0.2)),
    }
    for label, arguments in cases.items():
        outcomes = []
        for backend in (native, None):
            monkeypatch.setattr(compute, "_native", backend)
            with np.errstate(all="ignore"):
                try:
                    values, locs, scales, shapes = arguments
                    parameters = {"loc": locs, "scale": scales, "shape": shapes}
                    result = _distributions.loglogistic.transform(None, values, parameters, None, "normal", "classic")
                    outcomes.append(("ok", result.shape))
                except ValueError as error:
                    outcomes.append(("raises", type(error)))
        assert outcomes[0] == outcomes[1], label


def _glo_cdf_gate_outcomes(monkeypatch, values, parameters):
    """Run the supplied-parameter transform on both backends; return both outcomes and the kernels reached."""

    def run():
        return compute.transform_fitted_loglogistic(
            values, _DATA_START, 1981, 2010, _MONTHLY, *parameters, output_scale="probability"
        )

    recorder = _Recorder(native)
    with conftest.native_errstate({"loglogistic_cdf"}):
        monkeypatch.setattr(compute, "_native", recorder)
        rust = run()
        monkeypatch.setattr(compute, "_native", None)
        python = run()
    return rust, python, recorder.calls


def test_loglogistic_cdf_kernel_runs_for_aligned_float64_parameters(monkeypatch, precips_mm_monthly):
    """The control for the gate tests below: the same call reaches the kernel when nothing blocks it."""
    parameters = _supplied_glo_parameters(precips_mm_monthly)
    rust, python, calls = _glo_cdf_gate_outcomes(monkeypatch, precips_mm_monthly, parameters)
    assert calls == {"loglogistic_cdf"}
    _assert_parity(rust, python)


def test_float32_values_keep_the_python_loglogistic_cdf(monkeypatch, precips_mm_monthly):
    """Both runs are Python here, so the gate is the whole test: no kernel means no backend to compare."""
    parameters = _supplied_glo_parameters(precips_mm_monthly)
    rust, python, calls = _glo_cdf_gate_outcomes(monkeypatch, precips_mm_monthly.astype(np.float32), parameters)
    assert "loglogistic_cdf" not in calls
    np.testing.assert_array_equal(rust, python)


def test_a_labelled_series_keeps_the_python_loglogistic_cdf(monkeypatch):
    """A 1-D ``DataArray`` declines before the column reshape, which a labelled array cannot take."""
    recorder = _Recorder(native)
    monkeypatch.setattr(compute, "_native", recorder)
    sample = np.array([-5.0, 0.5, 10.0])
    parameters = {"loc": 3.0, "scale": 2.0, "shape": 0.2}
    with conftest.native_errstate({"loglogistic_cdf"}):
        result = _distributions.loglogistic.cdf(xr.DataArray(sample, dims=["period"]), parameters)
        assert not recorder.calls
        # the control: the same series as a plain array reaches the kernel
        expected = _distributions.loglogistic.cdf(sample, parameters)
        assert recorder.calls == {"loglogistic_cdf"}
    np.testing.assert_allclose(np.asarray(result), expected, rtol=RTOL, atol=ATOL)


def test_loglogistic_cdf_does_not_drop_parameter_coordinates(monkeypatch):
    values = np.array([[-1.0, 1.0]])
    dims = ("year", "period")
    loc = xr.DataArray([[0.0, 0.0]], dims=dims, coords={"period": ["a", "b"]})
    scale = xr.DataArray([[2.0, 1.0]], dims=dims, coords={"period": ["b", "a"]})
    recorder = _Recorder(native)
    monkeypatch.setattr(compute, "_native", recorder)
    with conftest.native_errstate():
        _distributions.loglogistic.cdf(values, {"loc": loc.values, "scale": scale.values, "shape": 0.0})
        assert recorder.calls == {"loglogistic_cdf"}
        recorder.calls.clear()
        result = _distributions.loglogistic.cdf(values, {"loc": loc, "scale": scale, "shape": 0.0})
    assert not recorder.calls
    np.testing.assert_allclose(result, scipy.special.expit([[-1.0, 0.5]]), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("varying", ["loc", "scale", "shape"])
def test_year_varying_parameters_keep_the_python_loglogistic_cdf(monkeypatch, precips_mm_monthly, varying):
    """The transform rejects them, but the family CDF takes any caller's; the kernel takes one per step.

    One parameter varies along the years while the other two fit the kernel, so each per-column check is needed.
    """
    parameters = dict(zip(("loc", "scale", "shape"), _supplied_glo_parameters(precips_mm_monthly), strict=True))
    parameters[varying] = np.tile(parameters[varying], (precips_mm_monthly.shape[0], 1))
    recorder = _Recorder(native)
    monkeypatch.setattr(compute, "_native", recorder)
    with conftest.native_errstate({"loglogistic_cdf"}):
        result = _distributions.loglogistic.cdf(precips_mm_monthly, parameters)
        monkeypatch.setattr(compute, "_native", None)
        expected = _distributions.loglogistic.cdf(precips_mm_monthly, parameters)
    assert "loglogistic_cdf" not in recorder.calls
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "wrap",
    [
        pytest.param(lambda a: np.ma.masked_array(a, mask=np.arange(a.size) == 3), id="masked"),
        pytest.param(lambda a: xr.DataArray(a, dims=["period"]), id="dataarray"),
    ],
)
@pytest.mark.parametrize("position", [0, 1, 2], ids=["loc", "scale", "shape"])
def test_array_subclass_parameters_keep_the_python_loglogistic_cdf_gate(
    monkeypatch, precips_mm_monthly, wrap, position
):
    """A mask or labels mean something to the NumPy path; a bare buffer would drop them.

    Asked of the private CDF directly: the transform's own xarray arithmetic rejects a labelled parameter before
    it gets there, so a transform-level case would pass whatever the gate did.
    """
    parameters = _supplied_glo_parameters(precips_mm_monthly)
    recorder = _Recorder(native)
    monkeypatch.setattr(compute, "_native", recorder)
    with conftest.native_errstate({"loglogistic_cdf"}):
        assert _distributions.loglogistic._native_cdf(precips_mm_monthly, *parameters) is not None  # control
        assert recorder.calls == {"loglogistic_cdf"}
        recorder.calls.clear()
        parameters[position] = wrap(parameters[position])
        assert _distributions.loglogistic._native_cdf(precips_mm_monthly, *parameters) is None
    assert not recorder.calls


def test_a_series_keeps_the_leading_axis_of_a_parameter_on_the_native_path(monkeypatch):
    """A series is one column for the kernel; NumPy broadcasts a ``(1, 1)`` parameter to ``(1, n)``, so the kernel declines."""
    sample = np.array([-5.0, 0.5, 10.0])
    scalars = {"loc": 3.0, "scale": 2.0, "shape": 0.2}
    recorder = _Recorder(native)
    monkeypatch.setattr(compute, "_native", recorder)
    with conftest.native_errstate({"loglogistic_cdf"}):
        # the control: the same series with scalar parameters reaches the kernel
        control = _distributions.loglogistic.cdf(sample, {key: np.array(value) for key, value in scalars.items()})
        assert recorder.calls == {"loglogistic_cdf"}
        recorder.calls.clear()
        result = _distributions.loglogistic.cdf(sample, {key: np.array([[value]]) for key, value in scalars.items()})
    assert not recorder.calls
    assert control.shape == (3,)
    assert result.shape == (1, 3)
    np.testing.assert_allclose(result[0], control, rtol=1e-10)


def test_suitability_scores_the_loglogistic_candidate_through_the_kernel(
    monkeypatch, precips_mm_monthly, pet_thornthwaite_mm
):
    """``suitability`` enters the all-ignore policy itself, so a native build scores its PIT through ``loglogistic_cdf``."""

    def run():
        return suitability.compare_distributions(
            precips_mm_monthly.flatten(),
            3,
            index="spei",
            pet_mm=pet_thornthwaite_mm.flatten(),
            candidates=(indices.Distribution.loglogistic,),
            data_start_year=_DATA_START,
            calibration_year_initial=1981,
            calibration_year_final=2010,
            periodicity=_MONTHLY,
            n_bootstrap=0,
        )

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert {"loglogistic_parameters", "loglogistic_cdf"} <= calls
    assert rust.goodness_of_fit is not None
    assert python.goodness_of_fit is not None
    for field in ("ks_statistic", "ks_p_value_naive", "ad_statistic"):
        _assert_parity(getattr(rust.goodness_of_fit, field), getattr(python.goodness_of_fit, field))
    _assert_parity(rust.log_likelihood, python.log_likelihood)
    # most steps score a finite statistic, so the comparison above is of numbers and not of missing values
    assert np.count_nonzero(np.isfinite(python.goodness_of_fit.ks_statistic)) >= 6


def test_the_loglogistic_bootstrap_agrees_across_backends(monkeypatch, precips_mm_monthly, pet_thornthwaite_mm):
    """A refit's PIT can reach the kernel, so the bootstrap p-values are compared on both backends."""

    def run():
        return suitability.compare_distributions(
            precips_mm_monthly.flatten(),
            3,
            index="spei",
            pet_mm=pet_thornthwaite_mm.flatten(),
            candidates=(indices.Distribution.loglogistic,),
            data_start_year=_DATA_START,
            calibration_year_initial=1981,
            calibration_year_final=2010,
            periodicity=_MONTHLY,
            n_bootstrap=9,
            seed=7,
        )

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert "loglogistic_cdf" in calls
    # A p-value is a replicate count, and a replicate whose statistic lands within the kernel's 1e-10 of the
    # observed one may count on one backend and not the other, so one replicate of slack is allowed.
    slack = 1.0 / 10.0
    for field in ("ks_p_value_bootstrap", "ad_p_value_bootstrap"):
        difference = np.abs(getattr(rust.goodness_of_fit, field) - getattr(python.goodness_of_fit, field))
        assert np.all(difference[np.isfinite(difference)] <= slack), field
    _assert_parity(rust.goodness_of_fit.bootstrap_failed_share, python.goodness_of_fit.bootstrap_failed_share)


def test_numpy_error_policy_keeps_the_python_loglogistic_cdf(monkeypatch, precips_mm_monthly):
    """Outside the all-ignore policy the kernel declines, so the caller's reporting reaches NumPy."""
    parameters = _supplied_glo_parameters(precips_mm_monthly)
    recorder = _Recorder(native)
    monkeypatch.setattr(compute, "_native", recorder)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compute.transform_fitted_loglogistic(precips_mm_monthly, _DATA_START, 1981, 2010, _MONTHLY, *parameters)
    assert not recorder.calls, "the default NumPy error policy is not all-ignore"


def _supplied_pearson_parameters(values: np.ndarray) -> list[np.ndarray]:
    with np.errstate(all="ignore"):
        return [np.array(a) for a in compute.pearson_parameters(values, _DATA_START, 1981, 2010, _MONTHLY)[:4]]


def _pearson_cdf_gate_outcomes(monkeypatch, values, parameters):
    """Run the supplied-parameter transform on both backends; return both outcomes and the kernels reached."""

    def run():
        try:
            return compute.transform_fitted_pearson(
                values, _DATA_START, 1981, 2010, _MONTHLY, *parameters, output_scale="probability"
            )
        except ValueError as error:  # a DataArray fails inside xarray on the Python path
            return type(error)

    recorder = _Recorder(native)
    with np.errstate(all="ignore"):
        monkeypatch.setattr(compute, "_native", recorder)
        rust = run()
        monkeypatch.setattr(compute, "_native", None)
        python = run()
    return rust, python, recorder.calls


def test_pearson_cdf_kernel_runs_for_aligned_float64_parameters(monkeypatch, precips_mm_monthly):
    """The control for the gate tests below: the same call reaches the kernel when nothing blocks it."""
    parameters = _supplied_pearson_parameters(precips_mm_monthly)
    rust, python, calls = _pearson_cdf_gate_outcomes(monkeypatch, precips_mm_monthly, parameters)
    assert calls == {"pearson_cdf"}
    _assert_parity(rust, python)


def test_float32_values_keep_the_python_pearson_cdf(monkeypatch, precips_mm_monthly):
    """Both runs are Python here, so the gate is the whole test: no kernel means no backend to compare."""
    parameters = _supplied_pearson_parameters(precips_mm_monthly)
    rust, python, calls = _pearson_cdf_gate_outcomes(monkeypatch, precips_mm_monthly.astype(np.float32), parameters)
    assert "pearson_cdf" not in calls
    np.testing.assert_array_equal(rust, python)


def test_a_labelled_series_keeps_the_python_pearson_cdf(monkeypatch):
    """A 1-D ``DataArray`` declines before the column reshape, which a labelled array cannot take."""
    recorder = _Recorder(native)
    monkeypatch.setattr(compute, "_native", recorder)
    sample = np.array([-5.0, 0.5, 10.0])
    parameters = {"skew": 1.2, "loc": 30.0, "scale": 25.0}
    with np.errstate(all="ignore"):
        result = _distributions.pearson.cdf(xr.DataArray(sample, dims=["period"]), parameters)
    assert not recorder.calls
    np.testing.assert_array_equal(result, scipy.stats.pearson3.cdf(sample, 1.2, loc=30.0, scale=25.0))


def test_year_varying_parameters_keep_the_python_pearson_cdf(monkeypatch, precips_mm_monthly):
    """The transform rejects them, but the family CDF takes any caller's; the kernel takes one per step."""
    shape = precips_mm_monthly.shape
    parameters = {"skew": np.full(shape, 1.2), "loc": np.full(shape, 30.0), "scale": np.full(shape, 25.0)}
    recorder = _Recorder(native)
    monkeypatch.setattr(compute, "_native", recorder)
    with np.errstate(all="ignore"):
        result = _distributions.pearson.cdf(precips_mm_monthly, parameters)
    assert "pearson_cdf" not in recorder.calls
    np.testing.assert_array_equal(result, scipy.stats.pearson3.cdf(precips_mm_monthly, 1.2, loc=30.0, scale=25.0))


@pytest.mark.parametrize(
    "wrap",
    [
        pytest.param(lambda a: np.ma.masked_array(a, mask=np.arange(a.size) == 3), id="masked"),
        pytest.param(lambda a: xr.DataArray(a, dims=["period"]), id="dataarray"),
    ],
)
def test_array_subclass_parameters_keep_the_python_pearson_cdf(monkeypatch, precips_mm_monthly, wrap):
    """A mask or labels mean something to the NumPy path; a bare buffer would drop them.

    Asked of the private CDF directly: the transform's own xarray arithmetic rejects a labelled parameter before
    it gets there, so a transform-level case would pass whatever the gate did.
    """
    _, locs, scales, skews = _supplied_pearson_parameters(precips_mm_monthly)
    recorder = _Recorder(native)
    monkeypatch.setattr(compute, "_native", recorder)
    with np.errstate(all="ignore"):
        assert _distributions.pearson._native_cdf(precips_mm_monthly, skews, locs, scales) is not None  # control
        assert recorder.calls == {"pearson_cdf"}
        recorder.calls.clear()
        assert _distributions.pearson._native_cdf(precips_mm_monthly, wrap(skews), locs, scales) is None
    assert not recorder.calls


def test_numpy_error_policy_keeps_the_python_pearson_cdf(monkeypatch, precips_mm_monthly):
    """Outside the all-ignore policy the kernel declines, so the caller's reporting reaches SciPy."""
    parameters = _supplied_pearson_parameters(precips_mm_monthly)
    recorder = _Recorder(native)
    monkeypatch.setattr(compute, "_native", recorder)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compute.transform_fitted_pearson(precips_mm_monthly, _DATA_START, 1981, 2010, _MONTHLY, *parameters)
    assert not recorder.calls, "the default NumPy error policy is not all-ignore"


# --- spatial blocks ------------------------------------------------------------------


def _spatial_block(precips_mm_monthly: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    block = precips_mm_monthly.flatten()[:, None, None] * rng.uniform(0.5, 1.5, (1, 3, 4))
    block = _with_zeros(block, 0.1, seed=seed + 1)
    block[:, 0, 0] = np.nan
    block[:, 1, 1] = 0.0
    return block


def test_spi_pearson_spatial_block(monkeypatch, precips_mm_monthly):
    block = _spatial_block(precips_mm_monthly, 20)
    run = _spi_pearson(block, 6, 1981, 2010, spatial_time_major=True)
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == _PEARSON_SPATIAL | {"trailing_sum"}
    _assert_parity(rust, python)


@pytest.mark.parametrize("distribution", [indices.Distribution.pearson, indices.Distribution.loglogistic])
def test_spei_spatial_block(monkeypatch, precips_mm_monthly, pet_thornthwaite_mm, distribution):
    precips = _spatial_block(precips_mm_monthly, 22)
    pet = pet_thornthwaite_mm.flatten()[:, None, None] * np.ones((1, 3, 4))
    run = lambda: indices.spei(  # noqa: E731
        precips, pet, 3, distribution, _MONTHLY, _DATA_START, 1981, 2010, spatial_time_major=True
    )
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == (_PEARSON_SPATIAL if distribution == indices.Distribution.pearson else _GLO) | {"trailing_sum"}
    _assert_parity(rust, python)


def _failing_pearson_block(precips_mm_monthly: np.ndarray) -> np.ndarray:
    """Eleven of twelve calendar months fail: ten dry, one constant (lambda_2 = 0), one healthy."""
    block = precips_mm_monthly.copy()
    block[:, :10] = 0.0
    block[:, 10] = 7.0
    return block


def _failing_loglogistic_block(precips_mm_monthly: np.ndarray) -> np.ndarray:
    """Eleven of twelve calendar months fail: nine missing, one constant, one with two valid values."""
    block = precips_mm_monthly.copy()
    block[:, :9] = np.nan
    block[:, 9] = 7.0
    block[:, 10] = np.nan
    block[[90, 91], 10] = [1.0, 2.0]
    return block


def _goodness_of_fit_kernels(kernel: str, spatial: bool) -> set[str]:
    """The kernels that the goodness-of-fit check of a fit reaches: Pearson's K-S one, or its CDF for a grid."""
    if kernel != "pearson_parameters":
        return set()
    return {"pearson_cdf" if spatial else "pearson_ks_statistics"}


def _failed_fit_parity(
    monkeypatch, caplog, fit, block: np.ndarray, kernel: str
) -> tuple[set[str], np.ndarray, list[tuple[str, str]]]:
    """Fit a block that fails eleven of twelve calendar months on both backends and assert what they share.

    The failed-fit count behind the high-failure-rate warning, the warning events and the parameters agree.
    Returns the native kernels called, the NumPy parameters and the NumPy warning events for the caller's checks.
    """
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
        parameters = np.stack(fit(block, _DATA_START, 1981, 2010, _MONTHLY))
        events = [
            (record.levelname, str(record.msg.get("event")))
            for record in caplog.records
            if isinstance(record.msg, dict) and record.name != "climate_indices.lmoments"
        ]
        return parameters, list(seen), events

    recorder = _Recorder(native)
    with conftest.native_errstate({kernel}):
        monkeypatch.setattr(compute, "_native", recorder)
        rust, rust_counts, rust_events = run()
        monkeypatch.setattr(compute, "_native", None)
        python, python_counts, python_events = run()
    expected_total = block[0].size
    assert python_counts == [(11 * (expected_total // 12), expected_total)]
    assert rust_counts == python_counts
    assert rust_events == python_events
    _assert_parity(rust, python)
    return recorder.calls, python, python_events


@pytest.mark.parametrize("spatial", [False, True], ids=["monthly-series", "spatial-block"])
@pytest.mark.parametrize(
    ("fit", "make_block", "kernel"),
    [
        (compute.pearson_parameters, _failing_pearson_block, "pearson_parameters"),
        (compute.loglogistic_parameters, _failing_loglogistic_block, "loglogistic_parameters"),
    ],
    ids=["pearson", "loglogistic"],
)
def test_failed_fit_counts_and_warning_events_match(
    monkeypatch, caplog, precips_mm_monthly, fit, make_block, kernel, spatial
):
    """The failed-fit count behind the high-failure-rate warning, and the events it emits, agree."""
    block = make_block(precips_mm_monthly)
    if spatial:
        block = block[:, :, None] * np.ones((1, 1, 3))
    calls, _, events = _failed_fit_parity(monkeypatch, caplog, fit, block, kernel)
    assert calls == {kernel} | _goodness_of_fit_kernels(kernel, spatial)
    assert any("failure" in event.lower() for _, event in events), "the case must trigger the warning"


@pytest.mark.parametrize("spatial", [False, True], ids=["monthly-series", "spatial-block"])
@pytest.mark.parametrize(
    ("fit", "kernel"),
    [
        (compute.pearson_parameters, "pearson_parameters"),
        (compute.loglogistic_parameters, "loglogistic_parameters"),
    ],
    ids=["pearson", "loglogistic"],
)
def test_failures_below_the_high_rate_threshold_are_summarized(
    monkeypatch, caplog, precips_mm_monthly, fit, kernel, spatial
):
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
        fit(block, _DATA_START, 1981, 2010, _MONTHLY)
        return [
            record.msg
            for record in caplog.records
            if isinstance(record.msg, dict) and record.msg.get("event") == "distribution_fitting_failures"
        ]

    recorder = _Recorder(native)
    with conftest.native_errstate({kernel}):
        monkeypatch.setattr(compute, "_native", recorder)
        rust = summaries()
        monkeypatch.setattr(compute, "_native", None)
        python = summaries()
    assert recorder.calls == {kernel} | _goodness_of_fit_kernels(kernel, spatial)
    cells = block[0].size // 12
    for events in (rust, python):
        assert len(events) == 1
        assert (events[0]["failure_count"], events[0]["total_count"]) == (cells, 12 * cells)


# --- routing -------------------------------------------------------------------------


@pytest.mark.parametrize("bad_value", [np.inf, -np.inf, 1.7e308, 1e101])
def test_unbounded_calibration_values_keep_the_python_fit(monkeypatch, precips_mm_monthly, bad_value):
    """An infinity or an overflowing weight makes the L-moments NaN, where the Python fits differ.

    The guard is conservative: anything past 1e100 stays on Python, overflowing or not.
    """
    values = precips_mm_monthly.copy()
    values[90, 3] = bad_value
    for fit in (compute.pearson_parameters, compute.loglogistic_parameters):
        recorder = _Recorder(native)
        monkeypatch.setattr(compute, "_native", recorder)
        with conftest.native_errstate():
            fit(values, _DATA_START, 1981, 2010, _MONTHLY)
        # Pearson's goodness-of-fit check scores through the CDF kernel
        expected = {"pearson_cdf"} if fit is compute.pearson_parameters else set()
        assert recorder.calls == expected, fit.__name__


def test_float32_and_masked_blocks_keep_the_python_fit(monkeypatch, precips_mm_monthly):
    recorder = _Recorder(native)
    monkeypatch.setattr(compute, "_native", recorder)
    with conftest.native_errstate():
        compute.pearson_parameters(precips_mm_monthly.astype(np.float32), _DATA_START, 1981, 2010, _MONTHLY)
        compute.loglogistic_parameters(np.ma.masked_less(precips_mm_monthly, 1.0), _DATA_START, 1981, 2010, _MONTHLY)
    # Pearson's goodness-of-fit check scores through the CDF kernel
    assert recorder.calls == {"pearson_cdf"}


def test_numpy_error_policy_keeps_the_python_fit(monkeypatch, precips_mm_monthly):
    recorder = _Recorder(native)
    monkeypatch.setattr(compute, "_native", recorder)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compute.pearson_parameters(precips_mm_monthly, _DATA_START, 1981, 2010, _MONTHLY)
        compute.loglogistic_parameters(precips_mm_monthly, _DATA_START, 1981, 2010, _MONTHLY)
    assert not recorder.calls, "the default NumPy error policy is not all-ignore"


def test_climate_indices_warnings_are_unchanged(monkeypatch, precips_mm_monthly):
    """The failure-rate and data-quality warnings come from Python on both paths."""
    gappy = _with_zeros(precips_mm_monthly, 0.9, seed=30).flatten()
    gappy[: 12 * 100] = np.nan

    def warning_types(backend):
        recorder = _Recorder(backend) if backend is not None else None
        monkeypatch.setattr(compute, "_native", recorder)
        with warnings.catch_warnings(record=True) as caught, np.errstate(all="ignore"):
            warnings.simplefilter("always")
            _spi_pearson(gappy, 3, 1990, 2017)()
        categories = sorted(
            {
                (w.category.__name__, str(w.message))
                for w in caught
                if issubclass(w.category, Warning) and "climate_indices" in w.category.__module__
            }
        )
        return categories, (recorder.calls if recorder is not None else set())

    rust, rust_calls = warning_types(native)
    python, _ = warning_types(None)
    assert rust == python
    assert rust, "the case is meant to trigger at least one data-quality warning"
    assert rust_calls, "the native arm must actually reach the Rust kernels"


# --- the kernels against their SciPy and Python primitives ---------------------------


def test_pearson_cdf_matches_scipy_across_parameters():
    rng = np.random.default_rng(40)
    count = 30_000
    skews = np.concatenate([rng.uniform(-3.0, 3.0, count), rng.uniform(-3e-5, 3e-5, 500), [0.0, 1.6e-5, -1.6e-5]])
    locs = rng.uniform(-50.0, 50.0, skews.size)
    scales = np.exp(rng.uniform(-2.0, 4.0, skews.size))
    values = locs + scales * rng.normal(0.0, 2.5, skews.size)
    ours = native.pearson_cdf(values[None, :], skews, locs, scales)[0]
    np.testing.assert_allclose(
        ours, scipy.stats.pearson3.cdf(values, skews, loc=locs, scale=scales), rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize("skew", [-1.5, -0.4, 0.4, 1.5, 3e-6])
def test_pearson_cdf_tails_keep_their_precision(skew):
    """Tail probabilities to a relative tolerance, and near-1 ones through the index's transform.

    The comparison above uses ``atol=1e-10``, which hides a tail computed as ``1 - igam``;
    the Cephes ports exist because the transformed tails are ill-conditioned.
    """
    z = np.linspace(-14.0, 14.0, 561)
    ours = native.pearson_cdf(z[None, :], np.full(z.size, skew), np.zeros(z.size), np.ones(z.size))[0]
    expected = scipy.stats.pearson3.cdf(z, skew)
    np.testing.assert_allclose(ours, expected, rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(scipy.stats.norm.ppf(ours), scipy.stats.norm.ppf(expected), rtol=1e-10, atol=1e-10)


def test_pearson_cdf_edge_arguments_match_scipy():
    values = np.array([0.0, 1.0, np.inf, -np.inf, np.nan, 5.0, 5.0, 5.0, 5.0, 5.0])
    skews = np.array([1.0, 1.0, 1.0, -1.0, 1.0, np.nan, np.inf, 1.0, 1e300, 1e-300])
    locs = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.nan, 0.0, 0.0])
    scales = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    scales[2] = 0.0
    expected = scipy.stats.pearson3.cdf(values, skews, loc=locs, scale=scales)
    ours = native.pearson_cdf(values[None, :], skews, locs, scales)[0]
    np.testing.assert_allclose(ours, expected, rtol=1e-10, atol=1e-10, equal_nan=True)


@pytest.mark.parametrize("sample_size", [4, 5, 12, 30, 61])
def test_fits_match_the_python_lmoments_modules(sample_size):
    """The Rust fits against ``lmoments.fit`` and ``fit_glo`` on skewed, symmetric, and tied samples."""
    rng = np.random.default_rng(50 + sample_size)
    columns = [
        rng.gamma(0.8, 30.0, sample_size),
        rng.gamma(30.0, 3.0, sample_size),
        200.0 - rng.gamma(2.0, 20.0, sample_size),
        rng.normal(100.0, 15.0, sample_size),
        np.round(rng.gamma(2.0, 10.0, sample_size)),
    ]
    block = np.stack(columns, axis=1)
    p0, locs, scales, skews, pearson_valid = native.pearson_parameters(block)
    glo_locs, glo_scales, glo_shapes, glo_valid = native.loglogistic_parameters(block)
    for index, column in enumerate(columns):
        try:
            expected = lmoments.fit(column)
            assert pearson_valid[index]
            np.testing.assert_allclose(
                [locs[index], scales[index], skews[index]],
                [expected["loc"], expected["scale"], expected["skew"]],
                rtol=1e-10,
                atol=1e-10,
            )
        except ValueError:
            assert not pearson_valid[index]
        try:
            expected = lmoments.fit_glo(column)
            assert glo_valid[index]
            np.testing.assert_allclose(
                [glo_locs[index], glo_scales[index], glo_shapes[index]],
                [expected["loc"], expected["scale"], expected["shape"]],
                rtol=1e-10,
                atol=1e-10,
            )
        except ValueError:
            assert not glo_valid[index]
    assert (p0 == 0.0).all()


def test_pearson_scale_of_near_symmetric_samples_matches_python():
    """``exp(gammaln(a) - gammaln(a + 0.5))`` cancels ~12 digits for a near-zero L-skewness.

    SciPy's ``gammaln`` rounds to a different last bit with and without fused multiply-adds,
    so the Rust ``lgam`` mirrors the build's contraction (``special::mul_add``); without
    that, ``scale`` differed from the oracle by up to 5e-4 for |tau_3| below about 1.6e-3.
    """
    base = np.arange(1.0, 61.0)
    columns = []
    for bump in np.logspace(-4, 1, 200):
        column = base.copy()
        column[0] += bump
        columns.append(column)
    block = np.stack(columns, axis=1)

    _, scales, skews, valid = lmoments.fit_spatial(block)
    _, rust_scales, rust_skews, rust_valid = native.pearson_parameters(block)[1:]
    assert valid.all()
    assert rust_valid.all()
    assert np.abs(lmoments.samlmu(block)[2]).min() < 1e-4, "must reach the small-skew range"
    np.testing.assert_allclose(rust_scales, scales, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(rust_skews, skews, rtol=RTOL, atol=ATOL)
    # the single-series fit agrees on a few columns too
    for index in (0, 50, 100, 199):
        np.testing.assert_allclose(rust_scales[index], lmoments.fit(columns[index])["scale"], rtol=RTOL, atol=ATOL)


def test_loglogistic_fit_of_near_symmetric_samples_matches_python():
    """Both backends zero a GLO shape of at most 1e-6, on either side of the cutoff."""
    columns = []
    for bump in np.logspace(-5, 1, 200):
        column = np.arange(1.0, 61.0)
        column[-1] += bump
        columns.append(column)
    block = np.stack(columns, axis=1)

    locs, scales, shapes, valid = lmoments.fit_glo_spatial(block)
    rust_locs, rust_scales, rust_shapes, rust_valid = native.loglogistic_parameters(block)
    assert valid.all()
    assert rust_valid.all()
    assert (shapes == 0.0).any(), "must straddle the cutoff"
    assert (shapes != 0.0).any(), "must straddle the cutoff"
    np.testing.assert_allclose(rust_locs, locs, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(rust_scales, scales, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(rust_shapes, shapes, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_loglogistic_fit_matches_python_across_pelglo_branches(sign):
    """Rust GLO fit matches clean-room pelglo in the small-shape series and near-unit reflection."""
    # Centered ramp with large spread: exposes cancellation in (1 - gg) / k for 1e-6 < |k| < 1e-3
    # where loc is near zero so relative and absolute tolerances both bite.
    centered = (np.arange(1.0, 61.0) - 30.5) * 1e4
    series_near_cutoff = centered.copy()
    series_near_cutoff[-1] += 2e1  # |t3| ~ 3.3e-6, inside |k| < 1e-3 series
    series_below_switch = centered.copy()
    series_below_switch[-1] += 5.5e3  # |t3| ~ 9e-4, just below 1e-3
    direct_above_switch = centered.copy()
    direct_above_switch[-1] += 7.0e3  # |t3| ~ 1.1e-3, just above 1e-3
    # Shift location away from zero so 1-ulp libm differences in sin(pi * k) stay well inside rtol * |loc|.
    direct_above_switch += 5e4

    # Near |k| = 1: exposes sin(pi |k|) precision loss when not reflected about pi / 2.
    near_unit = np.full(60, 1.0)
    near_unit += np.arange(60.0) * 1e-11
    near_unit[-1] = 1e3

    block = sign * np.column_stack([series_near_cutoff, series_below_switch, direct_above_switch, near_unit])
    t3 = np.abs(lmoments._raw_moments(block)[3])
    assert 1e-6 < t3[0] < 1e-5
    assert 5e-4 < t3[1] < 1e-3
    assert 1e-3 < t3[2] < 2e-3
    assert 1.0 - t3[3] < 1e-10

    locs, scales, shapes, valid = lmoments.fit_glo_spatial(block)
    rust_locs, rust_scales, rust_shapes, rust_valid = native.loglogistic_parameters(block)
    assert valid.all()
    np.testing.assert_array_equal(rust_valid, valid)
    for actual, wanted in zip((rust_locs, rust_scales, rust_shapes), (locs, scales, shapes), strict=True):
        _assert_parity(np.asarray(actual), wanted)
    # Near unit shape, scale is ~1e-10 (comparable to ATOL), so atol=0.0 is needed to check reflected
    # sinc; scale is proportional to 1 - |shape| ~ 6e-12, so this also relies on bitwise-identical
    # L-moments between sample_lmoments and _raw_moments (1 ulp of t3 moves scale by ~2e-5 relative).
    np.testing.assert_allclose(rust_scales, scales, rtol=RTOL, atol=0.0)
    # Check the negative-stride view before asfortranarray copies it.
    expected = rust_locs, rust_scales, rust_shapes, rust_valid
    for view in (block[::-1], np.asfortranarray(block[::-1])):
        for actual, wanted in zip(native.loglogistic_parameters(view), expected, strict=True):
            np.testing.assert_array_equal(actual, wanted)


def test_loglogistic_fit_rejects_invalid_columns_as_python_does():
    """Columns with unusable L-moments (|t3| >= 1, constant, infinite, short, -0.0) match Python."""
    unit_skew = np.zeros(40)
    unit_skew[-1] = 1e-320
    unit_skew[-2] = 1e-322
    block = np.column_stack(
        [
            unit_skew,
            np.full(40, 990.1),
            np.where(np.arange(40) == 0, np.inf, np.arange(40.0)),
            np.where(np.arange(40) < 3, np.arange(40.0), np.nan),
            np.full(40, -0.0),
        ]
    )
    locs, scales, shapes, valid = lmoments.fit_glo_spatial(block)
    rust_locs, rust_scales, rust_shapes, rust_valid = native.loglogistic_parameters(block)
    assert not valid.any()
    np.testing.assert_array_equal(rust_valid, valid)
    np.testing.assert_array_equal(rust_locs, locs)
    np.testing.assert_array_equal(rust_scales, scales)
    np.testing.assert_array_equal(rust_shapes, shapes)


def test_small_skew_cdf_is_the_normal_cdf_in_both_tails():
    """A zero skew is the normal CDF, i.e. Cephes ``ndtr``, including its far tails."""
    z = np.array([-40.0, -8.0, -1.0, -0.1, 0.0, 0.1, 1.0, 8.0, 40.0])
    ours = native.pearson_cdf(z[None, :], np.zeros(z.size), np.zeros(z.size), np.ones(z.size))[0]
    np.testing.assert_allclose(ours, scipy.special.ndtr(z), rtol=1e-12, atol=0.0)


def test_loglogistic_cdf_matches_the_numpy_formula():
    rng = np.random.default_rng(60)
    count = 20_000
    shapes = np.concatenate([rng.uniform(-0.95, 0.95, count), [0.0, 1e-6, -1e-6, 2e-6, np.nan, 1.5]])
    locs = rng.uniform(-50.0, 50.0, shapes.size)
    scales = np.exp(rng.uniform(-2.0, 4.0, shapes.size))
    values = locs + scales * rng.normal(0.0, 3.0, shapes.size)
    ours = native.loglogistic_cdf(values[None, :], locs, scales, shapes)[0]
    with np.errstate(all="ignore"):
        z = (values - locs) / scales
        y = np.where(np.abs(shapes) <= 1e-6, z, -np.log(np.maximum(0.0, 1.0 - shapes * z)) / shapes)
        expected = np.clip(1.0 / (1.0 + np.exp(-y)), 0.0, 1.0)
    np.testing.assert_allclose(ours, expected, rtol=1e-10, atol=1e-10, equal_nan=True)


# --- censored L-moments and zero-inflated mixtures (#1755) ---------------------------

_ZERO_INFLATED = ["pe3", "gev", "glo"]


def _censoring_block() -> np.ndarray:
    """One column per censored-moment path, time on axis 0."""
    rng = np.random.default_rng(1755)
    position = np.arange(40)
    gamma = rng.gamma(2.0, 3.0, position.size)
    columns = [
        gamma,
        np.where(rng.random(position.size) < 0.3, np.nan, gamma),
        rng.normal(0.0, 4.0, position.size),
        -rng.gamma(2.0, 1.0, position.size),
        np.full(position.size, 990.1),  # a constant whose sums leave a rounding residue
        np.where(position == 3, np.inf, gamma),
        np.where(position == 3, -np.inf, gamma),
        np.where(position < 3, gamma, np.nan),
        np.full(position.size, np.nan),
        np.zeros(position.size),
        np.resize([1.0, 2.5, 4.0, 7.0, 9.0], position.size),  # tied with the 2.5 threshold
    ]
    return np.column_stack(columns)


def _shape_sweep() -> np.ndarray:
    """Positive samples whose L-skewness runs from strongly negative to strongly positive."""
    ranks = (np.arange(40) + 0.5) / 40
    # the GEV shape is zero near tau_3 = 0.1699
    near_gumbel = scipy.optimize.brentq(lambda power: lmoments.samlmu(ranks**power)[2] - 0.17, 1.1, 5.0)
    powers = [0.05, 0.5, 0.999, 1.0, 1.0 + 2e-6, 1.001, 1.1, near_gumbel, 2.0, 5.0, 20.0, 60.0]
    columns = [ranks**power for power in powers]
    columns += [2.0 - column for column in columns]  # mirrored: the opposite L-skewness
    return np.column_stack(columns)


def _zero_inflated_block() -> np.ndarray:
    """The shape sweep behind zeros of both signs and gaps, then the columns no fit accepts."""
    sweep = _shape_sweep()
    padding = np.full((12, sweep.shape[1]), np.nan)
    padding[:6] = 0.0
    padding[6] = -0.0
    block = np.vstack([padding, sweep])
    position = np.arange(block.shape[0])
    gamma = np.random.default_rng(1756).gamma(0.8, 5.0, position.size)
    columns = [
        np.zeros(position.size),
        np.where(position < 3, 1.0 + position, 0.0),  # three positive values
        np.full(position.size, np.nan),  # no observations
        np.where(position == 20, np.inf, gamma),
        np.where(position % 3 == 0, 0.0, 990.1),  # a constant positive part
        np.where(position % 4 == 0, 0.0, gamma),
    ]
    return np.column_stack([block, *columns])


@pytest.mark.parametrize("threshold", [-3.0, -0.0, 0.0, 2.5, 990.1, 1e9])
@pytest.mark.usefixtures("python_backend")
def test_censored_lmoments_match_python(threshold):
    block = _censoring_block()
    expected = lmoments.samlmu_censored(block, threshold)
    _assert_parity(native.samlmu_censored(block, threshold), expected)
    # neither time order nor memory layout may matter
    _assert_parity(native.samlmu_censored(np.asfortranarray(block[::-1]), threshold), expected)


@pytest.mark.usefixtures("python_backend")
def test_censored_lmoments_keep_a_negative_partial_scale():
    """At a negative threshold the surviving negative values rank above the censored zeros."""
    block = np.array([-5.0, -0.5, -0.4, -0.3, -0.2])[:, None]
    expected = lmoments.samlmu_censored(block, -1.0)
    assert expected[1, 0] < 0.0
    _assert_parity(native.samlmu_censored(block, -1.0), expected)


@pytest.mark.parametrize(("sign", "threshold"), [(1.0, 0.0), (-1.0, -2e12)])
@pytest.mark.usefixtures("python_backend")
def test_censored_lmoments_match_python_for_a_small_spread_at_large_magnitude(sign, threshold):
    block = sign * (1e12 + np.arange(40.0) * 1e-3)[:, None]
    assert np.all(block > threshold)
    _assert_parity(native.samlmu_censored(block, threshold), lmoments.samlmu_censored(block, threshold))


def test_zero_inflated_shape_sweep_reaches_every_estimator_branch():
    l_skewness = lmoments.samlmu(_shape_sweep())[2]
    gev_shape = lmoments.pelgev(0.0, 1.0, l_skewness)[2]
    # the GLO series, including shapes that the SPEI log-logistic fit would zero, and sine reflection
    assert np.any(np.abs(l_skewness) < 1e-3)
    assert np.any((np.abs(l_skewness) > 1e-8) & (np.abs(l_skewness) <= 1e-6))
    assert np.any(l_skewness > 0.5)
    assert np.any(l_skewness < -0.5)
    # the GEV upper-limit gap and the series of its location term
    assert np.any(gev_shape < -0.5)
    assert np.any(np.abs(gev_shape) < 1e-2)
    # outside the documented Pearson III divergence band
    assert np.max(np.abs(l_skewness)) < 0.9999


@pytest.mark.parametrize("distribution", _ZERO_INFLATED)
@pytest.mark.usefixtures("python_backend")
def test_zero_inflated_parameters_match_python(distribution):
    block = _zero_inflated_block()
    expected = lmoments.fit_zero_inflated(block, distribution)
    actual = native.zero_inflated_parameters(block, distribution)
    for ours, wanted in zip(actual, expected, strict=True):
        _assert_parity(ours, wanted)


@pytest.mark.parametrize("distribution", ["gev", "glo"])
@pytest.mark.parametrize("tail", ["upper", "lower"])
@pytest.mark.usefixtures("python_backend")
def test_zero_inflated_fit_matches_python_near_unit_l_skewness(distribution, tail):
    sample = 1.0 + np.arange(40.0) * 1e-6
    sample[-1] = 1e3
    if tail == "lower":
        sample = 1001.0 - sample
    block = sample[:, None]
    assert abs(lmoments.samlmu(block)[2, 0]) > 0.9999
    expected = lmoments.fit_zero_inflated(block, distribution)
    assert np.isfinite(expected).all()
    for ours, wanted in zip(native.zero_inflated_parameters(block, distribution), expected, strict=True):
        _assert_parity(ours, wanted)


def _zero_inflated_cdf_parameter_grid() -> tuple[np.ndarray, ...]:
    """Quantiles shaped (12, columns), then one zero mass, location, scale and shape per column.

    The columns cover every branch of the mixture: usable and unusable parameters, zero masses
    inside and outside [0, 1], and quantiles that are infinite, missing or overflow ``x - loc``.
    """
    quantiles = np.array([-np.inf, -1.0, -0.0, 0.0, 1e-300, 0.5, 1.0, 7.0, 50.0, 1.5e308, np.inf, np.nan])
    parameter_sets = [  # location, scale, shape
        (1.0, 2.0, 0.2),
        (1.0, 2.0, -0.2),
        (1.0, 2.0, 0.0),
        (1.0, 2.0, 1e-18),
        (5.0, 0.5, 2.5),
        (50.0, 2.0, -0.5),  # lower support bound 46, above most quantiles
        (1.0, 0.0, 0.2),
        (1.0, -1.0, 0.2),
        (1.0, np.nan, 0.2),
        (1.0, 2.0, np.nan),
        (np.nan, 2.0, 0.2),
        (np.inf, 2.0, 0.2),
        (1.0, np.inf, 0.2),
        (-1.5e308, 1e308, 0.1),  # x - loc overflows
    ]
    zero_masses = [0.0, 0.3, 1.0, -0.1, 1.1, np.nan]
    rows = [(zero_mass, *parameters) for zero_mass in zero_masses for parameters in parameter_sets]
    p0, loc, scale, shape = (np.array(column) for column in zip(*rows, strict=True))
    return np.repeat(quantiles[:, None], p0.size, axis=1), p0, loc, scale, shape


@pytest.mark.parametrize("distribution", _ZERO_INFLATED)
@pytest.mark.usefixtures("python_backend")
def test_zero_inflated_cdf_matches_python(distribution):
    values, p0, loc, scale, shape = _zero_inflated_cdf_parameter_grid()
    with np.errstate(all="ignore"):
        expected = lmoments.cdf_zero_inflated(values, p0, loc, scale, shape, distribution)
    _assert_parity(native.zero_inflated_cdf(values, p0, loc, scale, shape, distribution), expected)


def _error_outcome(run) -> tuple[type[BaseException], str]:
    with pytest.raises(ValueError) as caught:
        run()
    return type(caught.value), str(caught.value)


@pytest.mark.parametrize("threshold", [np.nan, np.inf, -np.inf])
@pytest.mark.usefixtures("python_backend")
def test_censored_kernel_rejects_a_non_finite_threshold_as_python_does(threshold):
    block = np.ones((5, 2))
    assert _error_outcome(lambda: native.samlmu_censored(block, threshold)) == _error_outcome(
        lambda: lmoments.samlmu_censored(block, threshold)
    )


@pytest.mark.usefixtures("python_backend")
def test_zero_inflated_kernels_raise_the_python_errors():
    block = np.ones((5, 2))
    negative = np.where(np.eye(5, 2) == 1.0, -1.0, block)
    parameters = [np.ones(2)] * 4
    cases = [
        (
            lambda: native.zero_inflated_parameters(negative, "pe3"),
            lambda: lmoments.fit_zero_inflated(negative, "pe3"),
        ),
        (
            lambda: native.zero_inflated_parameters(negative, "gamma"),
            lambda: lmoments.fit_zero_inflated(negative, "gamma"),
        ),
        (
            lambda: native.zero_inflated_cdf(block, *parameters, "gamma"),
            lambda: lmoments.cdf_zero_inflated(block, *parameters, "gamma"),
        ),
    ]
    for ours, wanted in cases:
        assert _error_outcome(ours) == _error_outcome(wanted)


# --- the native boundary -------------------------------------------------------------


@pytest.mark.parametrize(
    ("kernel", "arguments"),
    [
        ("pearson_cdf", [np.ones((2, 12)), np.full(12, 0.5), np.zeros(12), np.ones(12)]),
        ("loglogistic_cdf", [np.ones((2, 12)), np.zeros(12), np.ones(12), np.full(12, 0.1)]),
        ("zero_inflated_cdf", [np.ones((2, 12)), np.zeros(12), np.zeros(12), np.ones(12), np.zeros(12), "gev"]),
    ],
)
def test_cdf_kernels_reject_a_parameter_of_the_wrong_length(kernel, arguments):
    arguments[2] = np.ones(11)
    kernel_function = getattr(native, kernel)
    with pytest.raises(ValueError, match="11"):
        kernel_function(*arguments)


# --- left-censored GEV and GLO fits (#1787) ------------------------------------------

_CENSORED_NATIVE = ["gev", "glo"]


def _censored_fit_block() -> np.ndarray:
    """Columns spanning valid GEV/GLO fits (including near-zero cubic bridge) and the NaN paths."""
    rng = np.random.default_rng(1787)
    rows = 40
    position = np.arange(rows, dtype=float)
    base = _shape_sweep()  # 24 columns covering negative, near-zero, and positive shapes
    gumbel = scipy.stats.gumbel_r.rvs(loc=5.0, scale=2.0, size=rows, random_state=1787)
    logistic = scipy.stats.logistic.rvs(loc=5.0, scale=2.0, size=rows, random_state=1788)
    gamma = rng.gamma(2.0, 3.0, rows)
    extra = [
        gumbel,
        logistic,
        gamma,
        np.where(rng.random(rows) < 0.25, np.nan, gamma),
        np.arange(rows, dtype=float),  # all censored once the threshold reaches 40
        np.where(position < 3, 25.0 + position, 0.0),  # fewer than four values above threshold
        np.where(position < 4, 990.1, 0.0),  # no spread above threshold (rounding residue)
        np.full(rows, np.nan),  # all missing
        np.where(position == 10, np.inf, gamma + 25.0),
        np.where(position == 10, -np.inf, gamma + 25.0),
        # extreme heavy tail: shape outside (-1, 10) / (-1, 1)
        np.concatenate(([25.0, 25.0 + 1e-9, 25.0 + 2e-9, 1e15], np.zeros(rows - 4))),
    ]
    # GEV shape > 10 (outside upper bracket)
    steep_upper = np.full(rows, np.nan)
    steep_upper[:4] = [21.0, 22.0, 22.0, 22.0001]
    extra.append(steep_upper)
    return np.column_stack([base * 10.0 + 15.0, *extra])


@pytest.mark.parametrize("distribution", _CENSORED_NATIVE)
@pytest.mark.parametrize("threshold", [-50.0, 0.0, 17.5, 20.0])
def test_fit_censored_matches_python_across_shapes_and_nan_cases(monkeypatch, distribution, threshold):
    block = _censored_fit_block()
    rust, python, calls = conftest.rust_and_python(
        monkeypatch, lmoments, lambda: lmoments.fit_censored(block, threshold, distribution)
    )
    assert calls == {"fit_censored"}
    # parity of two all-NaN results would prove nothing, so the corpus must fit something
    assert np.isfinite(np.asarray(python[0])).any()
    for ours, wanted in zip(rust, python, strict=True):
        _assert_parity(ours, wanted)


@pytest.mark.parametrize("distribution", _CENSORED_NATIVE)
def test_fit_censored_returns_nan_for_a_fully_censored_column(monkeypatch, distribution):
    """A censored share of 1.0 is above the 0.999 limit, so both backends return NaN."""
    block = np.zeros((40, 2))
    block[:, 1] = np.linspace(0.0, 19.9, 40)
    rust, python, calls = conftest.rust_and_python(
        monkeypatch, lmoments, lambda: lmoments.fit_censored(block, 20.0, distribution)
    )
    assert calls == {"fit_censored"}
    assert np.isnan(rust[0][1])
    assert np.isnan(python[0][1])
    for ours, wanted in zip(rust, python, strict=True):
        _assert_parity(ours, wanted)


@pytest.mark.parametrize("distribution", _CENSORED_NATIVE)
def test_fit_censored_cubic_bridge_matches_python(monkeypatch, distribution):
    """Columns whose fitted shape is inside |k| < 1e-3 exercise the cubic bridge on both backends.

    Gumbel and logistic samples have true shape 0, and a 60-value L-moment fit scatters about it
    with a standard deviation near 0.1, so about 1% of the columns of a large seeded block land
    in the bridge: this block puts 14 to 42 of its 4000 columns there, and the test asserts a
    floor well below that, so it cannot pass without exercising the bridge.

    These are the fits on which the backends disagree. The weights are `(c0 a1 - c1 a0) / k`,
    whose numerator cancels by a factor near 5e3 at |k| = 1e-3, and this crate's `igam` sits up
    to 18 ulp from SciPy's `gammainc`, so the gap grows as 1/|k| and with the censored share.
    Measured over 100,000 gamma columns of 40 values per distribution: with nothing censored the
    fits are bit for bit equal, and with 14% censored all stay inside the 1e-10 contract; with
    50% censored the fits with |k| < 0.05 exceed it, by up to 23 times (about 2e-9) for
    |k| < 1e-3, and those with |k| >= 0.05 stay inside. This block shifts further right than that
    corpus: its thresholds censor 0%, then 19% of the GEV columns and 38% of the GLO ones, then
    49% and 58%. The whole test therefore uses `rtol=1e-8, atol=1e-9`; the strict contract is
    held by the shape sweep and the registry.
    """
    draw = scipy.stats.gumbel_r if distribution == "gev" else scipy.stats.logistic
    block = draw.rvs(loc=10.0, scale=3.0, size=(60, 4000), random_state=np.random.default_rng(17870))
    for threshold in (-100.0, 8.5, 11.0):
        rust, python, calls = conftest.rust_and_python(
            monkeypatch, lmoments, lambda t=threshold: lmoments.fit_censored(block, t, distribution)
        )
        assert calls == {"fit_censored"}
        assert np.count_nonzero(np.abs(python[2]) < 1e-3) >= 10
        for ours, wanted in zip(rust, python, strict=True):
            np.testing.assert_allclose(ours, wanted, rtol=1e-8, atol=1e-9, equal_nan=True)


@pytest.mark.parametrize("distribution", _CENSORED_NATIVE)
@pytest.mark.parametrize("length", [4000, 4005])
def test_fit_censored_high_censoring_boundary_matches_python(monkeypatch, distribution, length):
    """Censored share 0.999 fits; above 0.999 returns NaN on both backends.

    At share 0.999 the shape equation is nearly flat: d(E2/E1)/dk is about -1e-4 against a
    float64 evaluation noise of about 1e-11, so the root is determined only to about 1e-7.
    SciPy's and this crate's gamma and beta kernels differ by a few ulp, which moves the root
    by that much. For a smoothly spread four-value tail the gap is small (measured: relative
    7e-7 in `loc`, 8e-7 in `scale`, 1e-7 in `shape`), so that case uses `rtol=1e-5` with margin
    instead of the 1e-10 of well-conditioned shares.

    The gap is a property of the flat equation, not a bound on every sample: a heavy-tailed
    four-value column moves the root further, by up to 3.8e-2 relative in the GLO shape, so the
    heavy-tail case here uses `rtol=5e-2`. Neither backend's answer is more accurate there.
    """
    sample = np.zeros(length)
    sample[:4] = [1.0, 2.0, 3.5, 6.0]
    rust, python, calls = conftest.rust_and_python(
        monkeypatch, lmoments, lambda: lmoments.fit_censored(sample, 0.0, distribution)
    )
    assert calls == {"fit_censored"}
    assert all(isinstance(value, float) for value in rust)
    for ours, wanted in zip(rust, python, strict=True):
        np.testing.assert_allclose(ours, wanted, rtol=1e-5, atol=0.0, equal_nan=True)
    heavy_tail = np.zeros(length)
    heavy_tail[:4] = [1.38913, 3.26944, 39.70134, 48.05745]
    tail_rust, tail_python, calls = conftest.rust_and_python(
        monkeypatch, lmoments, lambda: lmoments.fit_censored(heavy_tail, 0.0, distribution)
    )
    assert calls == {"fit_censored"}
    for ours, wanted in zip(tail_rust, tail_python, strict=True):
        np.testing.assert_allclose(ours, wanted, rtol=5e-2, atol=0.0, equal_nan=True)


@pytest.mark.parametrize("distribution", _CENSORED_NATIVE)
def test_fit_censored_layouts_and_shapes_match_python(monkeypatch, distribution):
    """1-D, 2-D Fortran/reversed, and 3-D (contiguous and sliced) arrays match Python."""
    block = _censored_fit_block()[:, :6]
    threshold = 18.0
    for array in (
        block[:, 0],
        np.asfortranarray(block[::-1]),
        block.reshape(40, 2, 3),
        block.reshape(40, 2, 3)[:, :, ::2],
    ):
        rust, python, calls = conftest.rust_and_python(
            monkeypatch, lmoments, lambda arr=array: lmoments.fit_censored(arr, threshold, distribution)
        )
        assert calls == {"fit_censored"}
        assert np.isfinite(np.asarray(python[0])).any()
        for ours, wanted in zip(rust, python, strict=True):
            assert np.shape(ours) == np.shape(wanted)
            _assert_parity(ours, wanted)


@pytest.mark.parametrize("distribution", _CENSORED_NATIVE)
def test_fit_censored_overflow_and_large_offset_match_python(monkeypatch, distribution):
    """Large offsets far from threshold and restoring-origin overflow match Python."""
    cases = [
        (1e15 + np.array([0.0, 1.0, 2.0, 8.0, 13.0]), 0.0),
        (np.array([-13.0, -8.0, -5.0, -3.0, -2.0, -1.0]), -1e20),
        (1e308 + 1e300 * np.arange(5.0) ** 2, -1e308),
        (
            -np.finfo(float).max + 1e303 * np.array([0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            -np.finfo(float).max,
        ),
    ]
    for sample, threshold in cases:
        rust, python, calls = conftest.rust_and_python(
            monkeypatch, lmoments, lambda s=sample, t=threshold: lmoments.fit_censored(s, t, distribution)
        )
        assert calls == {"fit_censored"}
        for ours, wanted in zip(rust, python, strict=True):
            _assert_parity(ours, wanted)


def test_fit_censored_pe3_and_ineligible_inputs_stay_on_python(monkeypatch):
    """PE3, float32, masked arrays, and lists keep Python."""
    sample = np.array([0.0, 0.0, 1.0, 2.0, 3.5, 5.0, 8.0, 13.0])
    _, _, calls = conftest.rust_and_python(monkeypatch, lmoments, lambda: lmoments.fit_censored(sample, 0.0, "pe3"))
    assert calls == set()
    for bad in (sample.astype(np.float32), np.ma.array(sample), sample.tolist()):
        _, _, calls = conftest.rust_and_python(
            monkeypatch, lmoments, lambda inp=bad: lmoments.fit_censored(inp, 0.0, "gev")
        )
        assert calls == set()


def test_fit_censored_keeps_python_under_a_non_ignoring_error_policy(monkeypatch):
    """The kernel cannot report floating-point conditions, so a caller who asks for them keeps Python."""
    sample = np.array([0.0, 0.0, 1.0, 2.0, 3.5, 5.0, 8.0, 13.0])
    recorder = conftest.NativeRecorder(conftest.import_native())
    monkeypatch.setattr(lmoments, "_native", recorder)
    with np.errstate(all="ignore"):
        lmoments.fit_censored(sample, 0.0, "gev")
    assert recorder.calls == {"fit_censored"}  # the control: this input does reach the kernel
    recorder.calls.clear()
    for policy in ("warn", "raise"):
        with np.errstate(divide=policy, over=policy, invalid=policy):
            lmoments.fit_censored(sample, 0.0, "gev")
    assert recorder.calls == set()


@pytest.mark.usefixtures("python_backend")
def test_fit_censored_kernel_errors_match_python():
    block = np.ones((5, 2))
    for threshold in (np.nan, np.inf, -np.inf):
        assert _error_outcome(lambda t=threshold: native.fit_censored(block, t, "gev")) == _error_outcome(
            lambda t=threshold: lmoments.fit_censored(block, t, "gev")
        )
    with pytest.raises(ValueError, match="Unknown distribution"):
        native.fit_censored(block, 0.0, "pe3")
    with pytest.raises(ValueError, match="Unknown distribution"):
        native.fit_censored(block, 0.0, "gamma")


# --- censored L-moments and zero-inflated helpers (#1866) ----------------------------

# helper name -> the kernel it dispatches to
_DISPATCHED_KERNEL = {
    "samlmu_censored": "samlmu_censored",
    "fit_zero_inflated": "zero_inflated_parameters",
    "cdf_zero_inflated": "zero_inflated_cdf",
}


def _base_inputs(helper: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """Six columns of a dispatched helper's input, with one parameter per column for the CDF."""
    if helper == "samlmu_censored":
        return _censoring_block()[:, :6], []
    if helper == "fit_zero_inflated":
        return _zero_inflated_block()[:, :6], []
    quantiles = np.linspace(-1.0, 30.0, 40)[:, None] * np.linspace(0.8, 1.2, 6)
    return quantiles, [
        np.array([0.0, 0.3, 0.5, 0.1, 0.0, 0.2]),  # zero mass
        np.linspace(0.5, 3.0, 6),  # location
        np.linspace(1.0, 4.0, 6),  # scale
        np.array([0.2, -0.2, 0.0, 0.1, -0.1, 0.3]),  # shape
    ]


def _call(helper: str, array: Any, parameters: list[Any]) -> Callable[[], Any]:
    if helper == "samlmu_censored":
        return lambda: lmoments.samlmu_censored(array, 2.5)
    if helper == "fit_zero_inflated":
        return lambda: lmoments.fit_zero_inflated(array, "gev")
    return lambda: lmoments.cdf_zero_inflated(array, *parameters, "gev")


def _finite_parts(result: Any) -> bool:
    """Whether every array a helper returned holds a finite value, so a parity check compares something."""
    return all(np.isfinite(part).any() for part in (result if isinstance(result, tuple) else (result,)))


def _assert_dispatched(helper: str, rust: Any, python: Any, calls: set[str]) -> None:
    assert calls == {_DISPATCHED_KERNEL[helper]}
    assert _finite_parts(python)
    conftest.assert_native_parity(rust, python)


def _read_only(array: np.ndarray) -> np.ndarray:
    copy = array.copy()
    copy.setflags(write=False)
    return copy


def _unaligned(array: np.ndarray) -> np.ndarray:
    """A copy of ``array`` at an address that is not a multiple of its itemsize."""
    copy = np.ndarray(array.shape, dtype=np.float64, buffer=bytearray(array.nbytes + 1), offset=1)
    copy[:] = array
    assert not copy.flags.aligned
    return copy


#: (time, six columns) as the layouts a caller passes: parameters follow the cells of the block
_LAYOUTS = {
    "columns": lambda block, parameters: (block, parameters),
    "one_dimensional": lambda block, parameters: (block[:, 0], [np.asarray(item[0]) for item in parameters]),
    "fortran_reversed": lambda block, parameters: (np.asfortranarray(block[::-1]), parameters),
    "negative_strides": lambda block, parameters: (block[::-1], [item[::-1] for item in parameters]),
    "read_only": lambda block, parameters: (_read_only(block), [_read_only(item) for item in parameters]),
    "three_dimensional": lambda block, parameters: (
        block.reshape(block.shape[0], 2, 3),
        [item.reshape(2, 3) for item in parameters],
    ),
    "sliced_three_dimensional": lambda block, parameters: (
        block.reshape(block.shape[0], 2, 3)[:, :, ::2],
        [item.reshape(2, 3)[:, ::2] for item in parameters],
    ),
}


@pytest.mark.parametrize("threshold", [-3.0, -0.0, 0.0, 2.5])
def test_samlmu_censored_dispatches_and_matches_python(monkeypatch, threshold):
    block = _censoring_block()
    rust, python, calls = conftest.rust_and_python(
        monkeypatch, lmoments, lambda: lmoments.samlmu_censored(block, threshold)
    )
    _assert_dispatched("samlmu_censored", rust, python, calls)


@pytest.mark.parametrize("distribution", _ZERO_INFLATED)
def test_fit_zero_inflated_dispatches_and_matches_python(monkeypatch, distribution):
    block = _zero_inflated_block()
    rust, python, calls = conftest.rust_and_python(
        monkeypatch, lmoments, lambda: lmoments.fit_zero_inflated(block, distribution)
    )
    _assert_dispatched("fit_zero_inflated", rust, python, calls)


def test_fit_zero_inflated_gev_matches_python_near_shape_minus_one(monkeypatch):
    block = np.array([0.0, 1.0, 2.0, 3.0, 1e10])
    rust, python, calls = conftest.rust_and_python(
        monkeypatch, lmoments, lambda: lmoments.fit_zero_inflated(block, "gev")
    )
    _assert_dispatched("fit_zero_inflated", rust, python, calls)


@pytest.mark.parametrize("distribution", _ZERO_INFLATED)
def test_cdf_zero_inflated_dispatches_and_matches_python(monkeypatch, distribution):
    values, p0, loc, scale, shape = _zero_inflated_cdf_parameter_grid()
    rust, python, calls = conftest.rust_and_python(
        monkeypatch, lmoments, lambda: lmoments.cdf_zero_inflated(values, p0, loc, scale, shape, distribution)
    )
    assert calls == {"zero_inflated_cdf"}
    # the grid holds unusable parameters, whose probabilities are NaN, but not only those
    assert np.isfinite(python).any()
    _assert_parity(rust, python)


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("helper", _DISPATCHED_KERNEL)
def test_dispatch_matches_python_across_layouts(monkeypatch, helper, layout):
    """Layouts give Python's shapes, leave the caller's array alone, and 1-D fits give floats."""
    array, parameters = _LAYOUTS[layout](*_base_inputs(helper))
    before = array.copy()
    rust, python, calls = conftest.rust_and_python(monkeypatch, lmoments, _call(helper, array, parameters))
    _assert_dispatched(helper, rust, python, calls)
    np.testing.assert_array_equal(array, before)
    expected_shape = {
        "samlmu_censored": (3, *array.shape[1:]),
        "fit_zero_inflated": array.shape[1:],
        "cdf_zero_inflated": array.shape,
    }[helper]
    for part in rust if isinstance(rust, tuple) else (rust,):
        assert np.shape(part) == expected_shape
    if helper == "fit_zero_inflated" and array.ndim == 1:
        assert all(type(part) is np.float64 for part in (*rust, *python))


_OTHER_INPUTS = {
    "float32": lambda block: block.astype(np.float32),
    # every seventh observation masked: a masked array stays on NumPy whatever it hides
    "masked": lambda block: np.ma.array(
        block, mask=np.isnan(block) | (np.arange(block.size).reshape(block.shape) % 7 == 0)
    ),
    "list": lambda block: block.tolist(),
    # the kernels reject an unaligned array, so the gate must send it to NumPy
    "unaligned": _unaligned,
}


@pytest.mark.parametrize("kind", _OTHER_INPUTS)
@pytest.mark.parametrize("helper", _DISPATCHED_KERNEL)
def test_inputs_the_kernel_cannot_take_stay_on_python(monkeypatch, helper, kind):
    block, parameters = _base_inputs(helper)
    run = _call(helper, _OTHER_INPUTS[kind](block), parameters)
    rust, python, calls = conftest.rust_and_python(monkeypatch, lmoments, run)
    assert calls == set()
    assert _finite_parts(python)
    conftest.assert_native_parity(rust, python)


_PARAMETER_KINDS = {
    "python_float": lambda parameter: float(parameter[2]),
    "float32": lambda parameter: parameter.astype(np.float32),
    "list": lambda parameter: parameter.tolist(),
    "masked": lambda parameter: np.ma.array(parameter, mask=[False, True, False, False, False, False]),
    "year_varying": lambda parameter: np.broadcast_to(parameter, (40, 6)).copy(),
    "unaligned": _unaligned,
}


@pytest.mark.parametrize("position", range(4), ids=["p0", "loc", "scale", "shape"])
@pytest.mark.parametrize("kind", _PARAMETER_KINDS)
def test_cdf_parameters_the_kernel_cannot_take_stay_on_python(monkeypatch, kind, position):
    """One parameter that is not a plain float64 array, or varies along time, keeps the whole call on NumPy."""
    quantiles, parameters = _base_inputs("cdf_zero_inflated")
    parameters[position] = _PARAMETER_KINDS[kind](parameters[position])
    rust, python, calls = conftest.rust_and_python(
        monkeypatch, lmoments, _call("cdf_zero_inflated", quantiles, parameters)
    )
    assert calls == set()
    assert _finite_parts(python)
    conftest.assert_native_parity(rust, python)


@pytest.mark.parametrize("form", ["one_row", "zero_dimensional"])
def test_cdf_parameters_broadcast_to_the_columns_in_the_kernel(monkeypatch, form):
    """A parameter with a leading axis of 1, or none, is one value per column, as NumPy broadcasts it."""
    quantiles, parameters = _base_inputs("cdf_zero_inflated")
    if form == "one_row":
        parameters = [item.reshape(1, 6) for item in parameters]
    else:
        parameters = [np.asarray(item[3]) for item in parameters]
    rust, python, calls = conftest.rust_and_python(
        monkeypatch, lmoments, _call("cdf_zero_inflated", quantiles, parameters)
    )
    _assert_dispatched("cdf_zero_inflated", rust, python, calls)
    assert rust.shape == quantiles.shape


def test_cdf_parameters_that_do_not_broadcast_raise_as_python_does(monkeypatch):
    quantiles, parameters = _base_inputs("cdf_zero_inflated")
    parameters[1] = np.ones(5)
    run = _call("cdf_zero_inflated", quantiles, parameters)
    conftest.disable_native(monkeypatch, "lmoments")
    expected = _error_outcome(run)
    recorder = conftest.NativeRecorder(conftest.import_native())
    with conftest.native_errstate():
        monkeypatch.setattr(lmoments, "_native", recorder)
        assert _error_outcome(run) == expected
    assert recorder.calls == set()


@pytest.mark.parametrize("helper", _DISPATCHED_KERNEL)
def test_a_non_ignoring_error_policy_keeps_python(monkeypatch, helper):
    """The kernels cannot report floating-point conditions, so a caller who asks for them keeps Python."""
    block, parameters = _base_inputs(helper)
    run = _call(helper, block, parameters)
    recorder = conftest.NativeRecorder(conftest.import_native())
    monkeypatch.setattr(lmoments, "_native", recorder)
    with conftest.native_errstate():
        run()
    assert recorder.calls == {_DISPATCHED_KERNEL[helper]}  # the control: this input does reach the kernel
    recorder.calls.clear()
    # each kind of floating-point error alone, so a guard that read only one of them would not pass
    for kind in ("divide", "over", "under", "invalid"):
        for policy in ("warn", "raise"):
            with np.errstate(all="ignore"), np.errstate(**{kind: policy}), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                run()
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        run()
    assert recorder.calls == set()


@pytest.mark.parametrize("helper", _DISPATCHED_KERNEL)
def test_a_stale_extension_without_the_kernel_keeps_python(monkeypatch, helper):
    """The stand-in has no kernel, so both runs take Python; this checks no error escapes, not parity."""
    block, parameters = _base_inputs(helper)
    run = _call(helper, block, parameters)
    stale = ModuleType("stale")
    with conftest.native_errstate():
        monkeypatch.setattr(lmoments, "_native", stale)
        stale_result = run()
        monkeypatch.setattr(lmoments, "_native", None)
        python = run()
    assert _finite_parts(python)
    conftest.assert_native_parity(stale_result, python)


@pytest.mark.parametrize("shape", [(0,), (0, 3), (3, 0), (0, 0), (5, 2, 0)])
@pytest.mark.parametrize("helper", _DISPATCHED_KERNEL)
def test_empty_arrays_dispatch_and_match_python(monkeypatch, helper, shape):
    empty = np.empty(shape)
    # distinct parameters, so a mis-wired keyword in the CDF branch cannot pass
    parameters = [np.full(shape[1:], value) for value in (0.25, 1.0, 2.0, 0.1)]
    rust, python, calls = conftest.rust_and_python(monkeypatch, lmoments, _call(helper, empty, parameters))
    assert calls == {_DISPATCHED_KERNEL[helper]}
    conftest.assert_native_parity(rust, python)


@pytest.mark.parametrize("helper", _DISPATCHED_KERNEL)
def test_zero_dimensional_arrays_stay_on_python(monkeypatch, helper):
    """A scalar has no time axis for the kernels' (time, cells) block, so it raises or returns as before."""
    scalar = np.array(1.0)
    run = _call(helper, scalar, [np.array(value) for value in (0.1, 1.0, 1.0, 0.1)])
    recorder = conftest.NativeRecorder(conftest.import_native())
    with conftest.native_errstate():
        monkeypatch.setattr(lmoments, "_native", None)
        python = _error_or_result(run)
        monkeypatch.setattr(lmoments, "_native", recorder)
        rust = _error_or_result(run)
    assert recorder.calls == set()
    assert rust == python


def _error_or_result(run: Callable[[], Any]) -> Any:
    try:
        return run()
    except ValueError as error:  # NumPy's AxisError is one
        return type(error), str(error)


_ARGUMENT_ERRORS = {
    "non_finite_threshold": lambda: lmoments.samlmu_censored(np.ones((5, 2)), np.nan),
    "unknown_fit_distribution": lambda: lmoments.fit_zero_inflated(np.ones((5, 2)), "gamma"),
    # the distribution is checked before the values, as it always was
    "unknown_distribution_before_negative_values": lambda: lmoments.fit_zero_inflated(-np.ones((5, 2)), "gamma"),
    "unknown_cdf_distribution": lambda: lmoments.cdf_zero_inflated(np.ones((5, 2)), *[np.ones(2)] * 4, "gamma"),
}


@pytest.mark.parametrize("case", _ARGUMENT_ERRORS)
def test_argument_errors_are_raised_before_the_kernel_runs(monkeypatch, case):
    run = _ARGUMENT_ERRORS[case]
    conftest.disable_native(monkeypatch, "lmoments")
    expected = _error_outcome(run)
    recorder = conftest.NativeRecorder(conftest.import_native())
    with conftest.native_errstate():
        monkeypatch.setattr(lmoments, "_native", recorder)
        assert _error_outcome(run) == expected
    assert recorder.calls == set()


def test_fit_zero_inflated_rejects_negative_values_in_the_kernel(monkeypatch):
    """The kernel's error is the Python one, so the public call raises it with dispatch on."""
    negative = np.where(np.eye(5, 2) == 1.0, -1.0, np.ones((5, 2)))

    def run() -> Any:
        return lmoments.fit_zero_inflated(negative, "pe3")

    conftest.disable_native(monkeypatch, "lmoments")
    expected = _error_outcome(run)
    recorder = conftest.NativeRecorder(conftest.import_native())
    with conftest.native_errstate():
        monkeypatch.setattr(lmoments, "_native", recorder)
        assert _error_outcome(run) == expected
    assert recorder.calls == {"zero_inflated_parameters"}


# --- the kernel boundary: empty, unaligned, and mistyped arguments --------------------


@pytest.mark.parametrize("shape", [(0, 12), (2, 0), (0, 0)])
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "reversed"])
@pytest.mark.usefixtures("python_backend")
def test_kernels_accept_empty_blocks(shape, strided):
    # a reversed empty block is a view whose pointer arithmetic would run past the buffer, so the guard is pinned
    empty = np.empty(shape)[::-1] if strided else np.empty(shape)
    parameters = np.ones(shape[1])
    *pearson, valid = native.pearson_parameters(empty)
    assert all(array.shape == (shape[1],) for array in pearson)
    assert valid.shape == (shape[1],)
    *glo, valid = native.loglogistic_parameters(empty)
    assert all(array.shape == (shape[1],) for array in glo)
    assert valid.shape == (shape[1],)
    assert not valid.any()
    *gev, valid = native.gev_parameters(empty)
    assert all(array.shape == (shape[1],) for array in gev)
    assert valid.shape == (shape[1],)
    assert not valid.any()
    assert native.pearson_cdf(empty, parameters, parameters, parameters).shape == shape
    assert native.loglogistic_cdf(empty, parameters, parameters, parameters).shape == shape
    _assert_parity(native.samlmu_censored(empty, 0.0), lmoments.samlmu_censored(empty, 0.0))
    for distribution in ("gev", "glo"):
        for ours, wanted in zip(
            native.fit_censored(empty, 0.0, distribution),
            lmoments.fit_censored(empty, 0.0, distribution),
            strict=True,
        ):
            _assert_parity(ours, wanted)
    fitted = native.zero_inflated_parameters(empty, "gev")
    for ours, wanted in zip(fitted, lmoments.fit_zero_inflated(empty, "gev"), strict=True):
        _assert_parity(ours, wanted)
    assert native.zero_inflated_cdf(empty, parameters, parameters, parameters, parameters, "glo").shape == shape


@pytest.mark.parametrize("layout", ["packed", "offset"])
def test_kernels_reject_unaligned_arrays(layout):
    def unaligned_like(original: np.ndarray) -> np.ndarray:
        if layout == "packed":
            array = np.zeros(original.shape, dtype=[("value", "f8"), ("flag", "u1")])["value"]
        else:
            array = np.ndarray(original.shape, dtype=np.float64, buffer=bytearray(original.nbytes + 1), offset=1)
        array[:] = original
        assert not array.flags.aligned
        return array

    block = np.arange(1.0, 25.0).reshape(2, 12)
    parameters = np.full(12, 0.5)
    unaligned_block = unaligned_like(block)
    for kernel in (native.pearson_parameters, native.loglogistic_parameters, native.gev_parameters):
        with pytest.raises(ValueError, match="unaligned float64 array"):
            kernel(unaligned_block)
    for kernel in (native.pearson_cdf, native.loglogistic_cdf):
        for position in range(4):
            arguments = [block, parameters, parameters, parameters]
            arguments[position] = unaligned_like(arguments[position])
            with pytest.raises(ValueError, match="unaligned float64 array"):
                kernel(*arguments)
    with pytest.raises(ValueError, match="unaligned float64 array"):
        native.samlmu_censored(unaligned_block, 0.0)
    with pytest.raises(ValueError, match="unaligned float64 array"):
        native.fit_censored(unaligned_block, 0.0, "gev")
    with pytest.raises(ValueError, match="unaligned float64 array"):
        native.zero_inflated_parameters(unaligned_block, "pe3")
    for position in range(5):
        arguments = [block, parameters, parameters, parameters, parameters]
        arguments[position] = unaligned_like(arguments[position])
        with pytest.raises(ValueError, match="unaligned float64 array"):
            native.zero_inflated_cdf(*arguments, "pe3")


def test_kernels_reject_another_dtype_or_rank():
    """The censored and GEV kernels take 2-D float64 blocks and one-dimensional float64 parameters."""
    block = np.ones((5, 2))
    parameters = np.ones(2)
    for kernel, arguments in [
        (native.gev_parameters, [block]),
        (native.samlmu_censored, [block, 3.0]),
        (native.fit_censored, [block, 3.0, "gev"]),
        (native.zero_inflated_parameters, [block, "pe3"]),
        (native.zero_inflated_cdf, [block, parameters, parameters, parameters, parameters, "pe3"]),
    ]:
        for position, argument in enumerate(arguments):
            if not isinstance(argument, np.ndarray):
                continue
            for broken in (argument.astype(np.float32), argument.reshape(-1)):
                if broken.dtype == argument.dtype and broken.shape == argument.shape:
                    continue
                with pytest.raises(TypeError):
                    kernel(*[broken if index == position else value for index, value in enumerate(arguments)])


def test_pearson_fit_diagnostics_zero_mass_uses_the_cdf_kernel(monkeypatch, precips_mm_monthly):
    """The zero mass is F(0) from the same kernel as the transform, not a SciPy fallback."""
    block = _spatial_block(precips_mm_monthly, 20)
    run = lambda: indices.fit_diagnostics(  # noqa: E731
        block, 3, indices.Distribution.pearson, 1981, 1981, 2010, _MONTHLY, spatial_time_major=True
    )
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert {"pearson_parameters", "pearson_cdf"} <= calls
    _assert_parity(rust.zero_mass, python.zero_mass)
    # the diagnostics statistics read the same kernel, so they need the cross-backend check too
    _assert_parity(rust.ks_statistic, python.ks_statistic)
    _assert_parity(rust.ks_p_value, python.ks_p_value)
    assert rust.fell_back_to_gamma == python.fell_back_to_gamma
    # the full (period, cell) parameters would make the kernel decline, so the one-row layout is what reaches it;
    # it also declines under any floating-point policy but all-ignore, which _rust_and_python sets above
    recorder = _Recorder(native)
    with monkeypatch.context() as patched, np.errstate(all="ignore"):
        patched.setattr(compute, "_native", recorder)
        zero_mass = _distributions.pearson.zero_mass(
            {
                "prob_zero": np.full((12, 3), 0.25),
                "loc": np.full((12, 3), 5.0),
                "scale": np.full((12, 3), 10.0),
                "skew": np.full((12, 3), 1.0),
            }
        )
    assert "pearson_cdf" in recorder.calls
    expected = 0.25 + 0.75 * scipy.stats.pearson3.cdf(0.0, 1.0, loc=5.0, scale=10.0)
    np.testing.assert_allclose(zero_mass, expected, rtol=1e-10, atol=1e-10)
