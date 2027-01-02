"""Seasonal calibration of probability-scale index outputs (#1588)."""

import dataclasses
import functools
import warnings

import dask
import numpy as np
import pandas as pd
import pytest
import scipy.stats
import xarray as xr

from climate_indices import _distributions, compute, fit_diagnostics, provenance, spi, standardized_index, suitability
from climate_indices.drought import indices
from climate_indices.exceptions import BetaFeatureWarning, ClimateIndicesWarning, InvalidArgumentError
from climate_indices.vocabulary import Distribution

START = 1980
MONTHLY = compute.Periodicity.monthly
DAILY = compute.Periodicity.daily
pytestmark = pytest.mark.filterwarnings("ignore::climate_indices.exceptions.BetaFeatureWarning")


def _pit(values, scale=1, *, distribution=Distribution.normal, **kwargs):
    return suitability.pit_uniformity(
        values, scale, distribution=distribution, periodicity=MONTHLY, data_start_year=START, **kwargs
    )


@pytest.mark.parametrize(
    ("distribution", "zero_handling"),
    [
        (Distribution.normal, "classic"),
        (Distribution.gamma, "classic"),
        (Distribution.pearson, "classic"),
        (Distribution.pearson, "center_of_mass"),
    ],
)
def test_known_cdf_has_nominal_size(distribution, zero_handling):
    rng = np.random.default_rng(1588)
    sample = rng.uniform(size=(40 * 12, 300))
    kwargs = {}
    if distribution is not Distribution.normal:
        exact_zero = rng.random(sample.shape) < 0.4
        trace = np.zeros_like(exact_zero)
        mixed = np.where(exact_zero, 0.4, 0.4 + 0.6 * sample)
        kwargs["prob_zero"] = np.full((12, 300), 0.4)
        if distribution is Distribution.pearson:
            # Gamma(4, 0.001) is Pearson Type III with skew=1 and a small trace fraction.
            precipitation = np.where(exact_zero, 0, scipy.stats.gamma.ppf(sample, a=4, scale=0.001))
            trace = (precipitation < 0.0005) & ~exact_zero
            shape = (12, 300, 1)
            mixed = indices.spi(
                precipitation[..., None],
                1,
                distribution,
                START,
                START,
                START + 39,
                MONTHLY,
                fitting_params={
                    "prob_zero": np.full(shape, 0.4),
                    "loc": np.full(shape, 0.004),
                    "scale": np.full(shape, 0.002),
                    "skew": np.ones(shape),
                },
                output_scale="probability",
                zero_handling=zero_handling,
            )[..., 0]
            assert trace.any()
            kwargs["trace_mask"] = trace
        zero_mask = exact_zero | trace
        kwargs["zero_mask"] = zero_mask
    else:
        mixed = sample

    result = _pit(mixed, distribution=distribution, spatial_time_major=True, **kwargs)
    # The two-sided 99.9% binomial acceptance interval for 3,600 independent tests at alpha=0.05.
    lower, upper = scipy.stats.binom.interval(0.999, 3600, 0.05)
    assert lower <= np.count_nonzero(result.ks_p_value_naive <= 0.05) <= upper
    if kwargs:
        np.testing.assert_array_equal(result.n_valid, (~zero_mask).reshape(40, 12, 300).sum(axis=0))
        np.testing.assert_allclose(result.zero_share, exact_zero.reshape(40, 12, 300).mean(axis=0))
        np.testing.assert_allclose(result.trace_share, trace.reshape(40, 12, 300).mean(axis=0))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_calibration_slice_and_statistics_match_independent_references(dtype):
    values = np.full((5, 12), 0.99, dtype=dtype)
    values[1:4, 0] = [0.2, 0.3, 0.9]
    values[1:4, 1] = [0, 1, np.nan]
    values[1:4, 2] = np.nan
    result = _pit(values, calibration_year_initial=START + 1, calibration_year_final=START + 3)
    january = values[1:4, 0].astype(float)
    expected = scipy.stats.kstest(january, "uniform")
    expected_ad = -3 - sum((2 * i - 1) * (np.log(january[i - 1]) + np.log(1 - january[-i])) for i in range(1, 4)) / 3
    # Three binary64 terms and exact K–S for this sample size.
    assert result.ks_statistic[0] == pytest.approx(expected.statistic, abs=1e-14)
    assert result.ks_p_value_naive[0] == pytest.approx(expected.pvalue, abs=1e-14)
    assert result.ad_statistic[0] == pytest.approx(expected_ad, abs=1e-14)
    np.testing.assert_array_equal(result.n_valid[:3], [3, 2, 0])
    assert np.isposinf(result.ad_statistic[1])
    assert np.isnan(result.ad_statistic[2])
    assert np.isnan(result.zero_share[2])


def test_small_continuous_probability_is_not_clipped():
    probability = 1e-100
    result = _pit(np.array([probability]))
    assert result.ad_statistic[0] == pytest.approx(-1 - np.log(probability) - np.log1p(-probability), rel=1e-14)


def test_masked_float32_uses_original_precision_at_the_zero_mass_boundary():
    values = np.ma.array(np.full(24, 0.7, dtype=np.float32), mask=np.arange(24) == 0)
    result = _pit(
        values, distribution=Distribution.gamma, prob_zero=np.full(12, 0.7), zero_mask=np.zeros(24, dtype=bool)
    )
    assert result.n_valid[0] == 1
    assert result.n_valid[1] == 2


def test_float32_zero_mass_preserves_the_upper_probability_endpoint():
    result = _pit(
        np.ones(24),
        distribution=Distribution.gamma,
        prob_zero=np.full(12, 0.1, dtype=np.float32),
        zero_mask=np.zeros(24, dtype=bool),
    )
    assert result.ks_statistic is not None
    assert result.ad_statistic is not None
    assert (result.ks_statistic == 1).all()
    assert np.isposinf(result.ad_statistic).all()


def test_seasonal_variance_in_spai_is_detected():
    rng = np.random.default_rng(410)
    precipitation = 200 + rng.normal(size=(120, 12)) * np.tile([1, 30], 6)
    probability = indices.spai(
        precipitation.ravel(), 1, Distribution.normal, START, START, START + 119, MONTHLY, output_scale="probability"
    )
    result = _pit(probability)
    assert np.all(result.ks_p_value_naive[::2] < 0.01)


def test_pearson_trace_mask_must_include_point_mass_and_reports_both_shares():
    precipitation = np.full((4, 12), 5.0)
    precipitation[:, 0] = [0.0, 0.0002, 3.0, np.nan]
    prob_zero = np.full(12, 0.4)
    values = indices.spi(
        precipitation.ravel(),
        1,
        Distribution.pearson,
        START,
        START,
        START + 3,
        MONTHLY,
        fitting_params={
            "prob_zero": prob_zero,
            "loc": np.full(12, 4.0),
            "scale": np.full(12, 2.0),
            "skew": np.ones(12),
        },
        zero_handling="center_of_mass",
        output_scale="probability",
    ).reshape(4, 12)
    exact_zero = precipitation == 0
    trace = (precipitation > 0) & (precipitation < 0.0005)
    np.testing.assert_array_equal(values[:2, 0], [0.2, 0.2])
    with pytest.raises(ValueError, match="zero_mask.*below prob_zero"):
        _pit(values, distribution=Distribution.pearson, prob_zero=prob_zero, zero_mask=exact_zero)
    result = _pit(
        values, distribution=Distribution.pearson, prob_zero=prob_zero, zero_mask=exact_zero | trace, trace_mask=trace
    )
    assert result.n_valid[0] == 1
    assert result.zero_share[0] == result.trace_share[0] == pytest.approx(1 / 3)
    # This Pearson Type III is a Gamma(4, 1) with a zero mass of 0.4.
    assert result.ks_statistic[0] == pytest.approx(1 - scipy.stats.gamma.cdf(3, a=4), abs=1e-14)


@pytest.mark.parametrize("zero_handling", ["classic", "center_of_mass", "mean_zero"])
def test_a_pearson_zero_mass_with_support_below_zero_is_accepted(zero_handling):
    precipitation = np.full(24, 5.0)
    precipitation[:12] = 0
    parameters = {
        "prob_zero": np.full(12, 0.4),
        "loc": np.full(12, 5.0),
        "scale": np.full(12, 10.0),
        "skew": np.ones(12),
    }
    probabilities = indices.spi(
        precipitation,
        1,
        Distribution.pearson,
        START,
        START,
        START + 1,
        MONTHLY,
        fitting_params=parameters,
        zero_handling=zero_handling,
        output_scale="probability",
    )

    # the premise: the marked probabilities carry the mass the fit puts below zero
    zero_mass = 0.4 + 0.6 * scipy.stats.pearson3.cdf(0.0, 1.0, loc=5.0, scale=10.0)
    expected = zero_mass if zero_handling == "classic" else zero_mass / 2
    np.testing.assert_allclose(probabilities[:12], expected, atol=1e-14)

    result = _pit(
        probabilities,
        distribution=Distribution.pearson,
        prob_zero=parameters["prob_zero"],
        zero_mask=precipitation == 0,
    )

    assert (result.zero_share == 0.5).all()
    # one positive value per step, so K-S is max(u, 1 - u) of the continuous PIT u = F(x)
    u = scipy.stats.pearson3.cdf(5.0, 1.0, loc=5.0, scale=10.0)
    np.testing.assert_allclose(result.ks_statistic, max(u, 1.0 - u), atol=1e-14)


def test_pearson_zero_masses_may_differ_between_calendar_steps_and_cells():
    # two years of two cells: exact zeros in the first cell and traces in the second, then rain
    precipitation = np.full((24, 2, 1), 5.0)
    precipitation[:12, 0] = 0.0
    precipitation[:12, 1] = 0.0003
    shape = (12, 2, 1)
    parameters = {
        "prob_zero": np.full(shape, 0.4),
        # every support starts below zero, and no two (step, cell) fits share an F(0)
        "loc": np.linspace(2.0, 8.0, 24).reshape(shape),
        "scale": np.full(shape, 10.0),
        "skew": np.ones(shape),
    }
    probabilities = indices.spi(
        precipitation,
        1,
        Distribution.pearson,
        START,
        START,
        START + 1,
        MONTHLY,
        fitting_params=parameters,
        output_scale="probability",
    )[..., 0]
    assert np.unique(probabilities[:12]).size == 24
    accumulated = precipitation[..., 0]

    result = _pit(
        probabilities,
        distribution=Distribution.pearson,
        prob_zero=parameters["prob_zero"][..., 0],
        zero_mask=accumulated < 0.0005,
        trace_mask=(accumulated > 0) & (accumulated < 0.0005),
        spatial_time_major=True,
    )

    np.testing.assert_array_equal(result.zero_share, np.tile([0.5, 0.0], (12, 1)))
    np.testing.assert_array_equal(result.trace_share, np.tile([0.0, 0.5], (12, 1)))


def test_pearson_marked_zeros_of_one_step_must_share_a_probability():
    values = np.full(24, 0.9)
    values[12] = 0.8
    with pytest.raises(ValueError, match="zero_mask.*incompatible"):
        _pit(values, distribution=Distribution.pearson, prob_zero=np.full(12, 0.4), zero_mask=np.ones(24, dtype=bool))


@pytest.mark.parametrize("marked_probability", [0.8, 1.0])
def test_pearson_unmarked_probability_cannot_fall_below_a_marked_zero(marked_probability):
    values = np.full((2, 12), marked_probability)
    values[1, 0] = 0.5  # above p0 but below the observed zero score of the same month
    zero_mask = np.zeros_like(values, dtype=bool)
    zero_mask[0] = True
    with pytest.raises(ValueError, match="unmasked probability is below a marked zero"):
        _pit(values, distribution=Distribution.pearson, prob_zero=np.full(12, 0.4), zero_mask=zero_mask)


@pytest.mark.parametrize(
    ("distribution", "p0", "probability"),
    # A Pearson zero mass m is at least p0, scored m or m / 2: nothing lies below p0 / 2 or between
    # 1/2 and p0. At p0 = 1 only 1 is scored, and at p0 = 0 nothing is a point mass.
    [
        (Distribution.gamma, 0.4, 0.9),
        (Distribution.gamma, 1.0, 0.5),
        (Distribution.pearson, 0.4, 0.1),
        (Distribution.pearson, 0.8, 0.6),
        (Distribution.pearson, 1.0, 0.7),
        (Distribution.pearson, 0.0, 0.6),
    ],
)
@pytest.mark.parametrize("all_masked", [False, True])
def test_incompatible_masked_probabilities_are_rejected(distribution, p0, probability, all_masked):
    mask = np.full(24, all_masked, dtype=bool)
    mask[0] = True
    values = np.full(24, probability)
    prob_zero = np.full(12, p0)
    with pytest.raises(ValueError, match="zero_mask.*incompatible"):
        _pit(values, distribution=distribution, prob_zero=prob_zero, zero_mask=mask)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("distribution", [Distribution.gamma, Distribution.pearson])
@pytest.mark.parametrize("zero_handling", ["classic", "center_of_mass", "mean_zero"])
def test_produced_point_mass_placements_are_accepted(dtype, distribution, zero_handling):
    precipitation = np.full(24, 5.0)
    precipitation[:12] = 0
    parameters = {"prob_zero": np.full(12, 0.7)}
    if distribution is Distribution.gamma:
        parameters.update(alpha=np.ones(12), beta=np.ones(12))
    else:
        parameters.update(loc=np.full(12, 4.0), scale=np.full(12, 2.0), skew=np.ones(12))
    probabilities = indices.spi(
        precipitation,
        1,
        distribution,
        START,
        START,
        START + 1,
        MONTHLY,
        fitting_params=parameters,
        zero_handling=zero_handling,
        output_scale="probability",
    ).astype(dtype)
    result = _pit(
        probabilities, distribution=distribution, prob_zero=parameters["prob_zero"], zero_mask=precipitation == 0
    )
    assert (result.n_valid == 1).all()
    assert (result.zero_share == 0.5).all()


def test_pearson_upper_support_point_mass_is_accepted_but_gamma_rejects_it():
    precipitation = np.zeros(24)
    probabilities = indices.spi(
        precipitation,
        1,
        Distribution.pearson,
        START,
        START,
        START + 1,
        MONTHLY,
        fitting_params={
            "prob_zero": np.full(12, 0.4),
            "loc": np.full(12, -4.0),
            "scale": np.full(12, 2.0),
            "skew": -np.ones(12),
        },
        output_scale="probability",
    )
    assert (probabilities == 1).all()
    result = _pit(
        probabilities, distribution=Distribution.pearson, prob_zero=np.full(12, 0.4), zero_mask=precipitation == 0
    )
    assert (result.zero_share == 1).all()
    with pytest.raises(ValueError, match="zero_mask.*incompatible"):
        _pit(probabilities, distribution=Distribution.gamma, prob_zero=np.full(12, 0.4), zero_mask=precipitation == 0)


@pytest.mark.parametrize("lazy", [False, True])
def test_xarray_rejects_incompatible_point_mass_mask(lazy):
    times = pd.date_range("1980-01-01", periods=24, freq="MS")
    values = xr.DataArray(np.full(24, 0.9), dims="time", coords={"time": times})
    mask = xr.ones_like(values, dtype=bool)
    p0 = xr.DataArray(np.full(12, 0.4), dims="month", coords={"month": np.arange(1, 13)})
    if lazy:
        values = values.chunk({"time": -1})
    diagnose = functools.partial(
        suitability.pit_uniformity, values, 1, distribution=Distribution.gamma, prob_zero=p0, zero_mask=mask
    )
    if lazy:
        result = diagnose()
        assert isinstance(result, xr.Dataset)
        with pytest.raises(ValueError, match="zero_mask.*incompatible"):
            result.compute()
    else:
        with pytest.raises(ValueError, match="zero_mask.*incompatible"):
            diagnose()


@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning:climate_indices.compute")
def test_gamma_spi_all_zero_month_has_share_but_no_statistics():
    times = pd.date_range(f"{START}-01-01", periods=60, freq="MS")
    values = np.repeat(np.arange(1.0, 6.0), 12)
    values[::12] = 0
    precipitation = xr.DataArray(values, dims="time", coords={"time": times}, attrs={"units": "mm"})
    fit = fit_diagnostics(precipitation, 1, Distribution.gamma)
    probabilities = spi(precipitation, 1, Distribution.gamma, output_scale="probability")
    result = suitability.pit_uniformity(
        probabilities, 1, distribution=Distribution.gamma, prob_zero=fit.prob_zero, zero_mask=precipitation == 0
    )

    assert isinstance(result, xr.Dataset)
    assert fit.prob_zero.sel(month=1).item() == 1
    assert (probabilities.isel(time=slice(None, None, 12)) == 0).all()
    january = result.sel(month=1)
    assert january.n_valid.item() == 0
    assert january.zero_share.item() == 1
    assert january.trace_share.item() == 0
    assert np.isnan(january.ks_statistic.item())
    assert np.isnan(january.ks_p_value_naive.item())
    assert np.isnan(january.ad_statistic.item())
    assert (result.n_valid.sel(month=slice(2, 12)) == 5).all()
    assert np.isfinite(result.ks_statistic.sel(month=slice(2, 12))).all()


def test_all_point_mass_has_share_but_no_statistics():
    probabilities = np.ones(24)
    result = _pit(
        probabilities, distribution=Distribution.gamma, prob_zero=np.ones(12), zero_mask=np.ones(24, dtype=bool)
    )
    assert (result.zero_share == 1).all()
    assert (result.trace_share == 0).all()
    assert (result.n_valid == 0).all()
    assert np.isnan(result.ks_statistic).all()


@pytest.mark.parametrize("distribution", ["empirical", "beta", Distribution.empirical, Distribution.beta])
def test_unsupported_distributions_are_rejected(distribution):
    with pytest.raises(InvalidArgumentError, match="distribution"):
        _pit(np.full(24, 0.5), distribution=distribution)


@pytest.mark.parametrize("distribution", list(_distributions.FAMILIES))
def test_the_gate_admits_a_distribution_unless_the_table_gives_it_no_likelihood(distribution):
    """Empirical and beta are the table families with no ``logpdf``; normal and t hold one and stay accepted."""
    rejected = distribution in {Distribution.empirical, Distribution.beta}
    if rejected:
        with pytest.raises(InvalidArgumentError, match="continuous Distribution member"):
            _pit(np.full(24, 0.5), distribution=distribution)
    else:
        assert (_pit(np.full(24, 0.5), distribution=distribution).n_valid == 2).all()


def test_the_gate_reads_the_tables_likelihood_not_the_family_name(monkeypatch):
    gev = _distributions.FAMILIES[Distribution.gev]
    empirical = _distributions.FAMILIES[Distribution.empirical]
    monkeypatch.setitem(_distributions.FAMILIES, Distribution.gev, dataclasses.replace(gev, logpdf=None))
    monkeypatch.setitem(
        _distributions.FAMILIES, Distribution.empirical, dataclasses.replace(empirical, logpdf=gev.logpdf)
    )

    with pytest.raises(InvalidArgumentError, match="continuous Distribution member"):
        _pit(np.full(24, 0.5), distribution=Distribution.gev)
    assert (_pit(np.full(24, 0.5), distribution=Distribution.empirical).n_valid == 2).all()


def test_zero_mass_inputs_require_a_mixed_distribution():
    with pytest.raises(ValueError, match="gamma or Pearson Type III"):
        _pit(np.full(24, 0.5), prob_zero=np.full(12, 0.5), zero_mask=np.ones(24, dtype=bool))


def test_ambiguous_spatial_shape_requires_an_explicit_layout():
    probabilities = np.full((24, 12, 2), 0.5)
    with pytest.raises(ValueError, match="spatial_time_major=True"):
        _pit(probabilities)
    assert (_pit(probabilities, spatial_time_major=True).n_valid == 2).all()


@pytest.mark.parametrize("value", [-0.1, 1.1, np.inf])
def test_invalid_probabilities_are_rejected(value):
    with pytest.raises(InvalidArgumentError, match="probabilities"):
        _pit(np.array([0.5, value]))


@pytest.mark.parametrize("lazy", [False, True])
def test_xarray_equals_numpy_with_mixed_cdf_and_transposed_inputs(lazy):
    rng = np.random.default_rng(171)
    raw = rng.uniform(size=(37, 3))
    prob_zero = rng.uniform(0, 0.5, size=(12, 3))
    p0 = prob_zero[np.arange(len(raw)) % 12]
    zero_mask = raw < p0
    probabilities = np.where(zero_mask, p0 / 2, p0 + (1 - p0) * raw)
    probabilities[:, 2] = np.nan
    times = pd.date_range(f"{START}-01-01", periods=len(raw), freq="MS")
    data = xr.DataArray(probabilities.T, dims=("cell", "date"), coords={"date": times, "cell": [10, 20, 30]})
    mask = data.copy(data=zero_mask.T).transpose()
    p0_data = xr.DataArray(prob_zero, dims=("month", "cell"), coords={"month": np.arange(1, 13), "cell": data.cell})
    if lazy:
        data = data.chunk({"cell": 1})
        mask = mask.chunk({"cell": 2})
    actual = suitability.pit_uniformity(
        data, 1, distribution=Distribution.gamma, time_dim="date", prob_zero=p0_data, zero_mask=mask
    )
    if lazy:
        assert actual.ks_statistic.chunks is not None
    expected = _pit(
        probabilities,
        distribution=Distribution.gamma,
        prob_zero=prob_zero,
        zero_mask=zero_mask,
        spatial_time_major=True,
    )
    actual = actual.compute()
    assert actual.ks_statistic.dims == ("month", "cell")
    assert actual.n_valid.dtype == np.int64
    for name in ("ks_statistic", "ks_p_value_naive", "ad_statistic", "n_valid", "zero_share", "trace_share"):
        np.testing.assert_array_equal(actual[name].values, getattr(expected, name))
    assert actual.attrs["calibration_year_final"] == START + 3


def test_xarray_refuses_misaligned_zero_mask():
    times = pd.date_range(f"{START}-01-01", periods=24, freq="MS")
    values = xr.DataArray(np.full(24, 0.4), dims="time", coords={"time": times})
    mask = xr.DataArray(np.zeros(24, dtype=bool), dims="time", coords={"time": times + pd.offsets.MonthBegin()})
    p0 = xr.DataArray(np.zeros(12), dims="month", coords={"month": np.arange(1, 13)})
    with pytest.raises(ValueError, match="join='exact'"):
        suitability.pit_uniformity(values, 1, distribution=Distribution.gamma, prob_zero=p0, zero_mask=mask)


@pytest.mark.parametrize("indexed", [False, True])
def test_xarray_refuses_mismatched_auxiliary_spatial_coordinates(indexed):
    times = pd.date_range(f"{START}-01-01", periods=24, freq="MS")
    values = xr.DataArray(
        np.full((24, 2), 0.4), dims=("time", "cell"), coords={"time": times, "latitude": ("cell", [5, 10])}
    )
    mask = values.copy(data=np.zeros((24, 2), dtype=bool)).assign_coords(latitude=("cell", [10, 5]))
    if indexed:
        values = values.set_xindex("latitude")
    p0 = xr.DataArray(np.zeros((12, 2)), dims=("month", "cell"), coords={"month": np.arange(1, 13)})
    with pytest.raises(ValueError, match="zero_mask.*latitude"):
        suitability.pit_uniformity(values, 1, distribution=Distribution.gamma, prob_zero=p0, zero_mask=mask)


def test_xarray_retains_primary_coordinates_and_records_diagnostic_metadata():
    times = pd.date_range(f"{START}-01-01", periods=24, freq="MS")
    values = xr.DataArray(
        np.full((24, 2), 0.4),
        dims=("time", "cell"),
        coords={"time": times, "latitude": ("cell", [5, 10])},
        attrs={
            "valid_min": 0,
            "valid_max": 1,
            "valid_range": [0, 1],
            "actual_range": [0.1, 0.9],
            "long_name": "Source index probability scale",
        },
    )
    mask = values.copy(data=np.zeros((24, 2), dtype=bool)).assign_coords(n_valid=("cell", [0, 0]))
    p0 = xr.DataArray(np.zeros((12, 2)), dims=("month", "cell"), coords={"month": np.arange(1, 13)})
    result = suitability.pit_uniformity(values, 1, distribution=Distribution.gamma, prob_zero=p0, zero_mask=mask)
    assert result.latitude.identical(values.latitude)
    assert (result.n_valid == 2).all()
    assert not {"valid_min", "valid_max", "valid_range", "actual_range"} & (
        result.attrs.keys() | result.n_valid.attrs.keys()
    )
    assert "long_name" not in result.n_valid.attrs
    assert result.n_valid.attrs[provenance.PROVENANCE_ATTR] == result.attrs[provenance.PROVENANCE_ATTR]


def _index_output(output_scale):
    """Return real index output on ``output_scale``, restricted to the [0, 1] that no value check can reject."""
    times = pd.date_range(f"{START}-01-01", periods=40 * 12, freq="MS")
    rain = xr.DataArray(
        np.random.default_rng(0).gamma(2, 45, times.size), dims="time", coords={"time": times}, attrs={"units": "mm"}
    )
    score = standardized_index(
        rain, scale=3, distribution=Distribution.gamma, periodicity=MONTHLY, output_scale=output_scale
    )
    # the scale is only in the provenance record; a hand-set attribute would hide that from these tests
    assert "output_scale" not in score.attrs
    return score.where((score >= 0) & (score <= 1))


def _forbid_compute(*args, **kwargs):
    raise AssertionError("the scale check must not compute a Dask input")


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("output_scale", ["normal", "bounded"])
def test_xarray_refuses_index_output_recorded_on_another_scale(output_scale, lazy):
    score = _index_output(output_scale)
    if lazy:
        score = score.chunk({"time": -1})
    with (
        dask.config.set(scheduler=_forbid_compute),
        pytest.raises(
            InvalidArgumentError,
            match=f"^probabilities must be on the probability scale, .*output_scale='{output_scale}'",
        ) as caught,
    ):
        suitability.pit_uniformity(score, 3, distribution=Distribution.gamma)
    assert caught.value.argument_name == "probabilities"
    assert caught.value.argument_value == repr(output_scale)


@pytest.mark.parametrize("lazy", [False, True])
def test_xarray_accepts_index_output_recorded_as_a_probability(lazy):
    score = _index_output("probability")
    expected = _pit(score.values, 3, distribution=Distribution.gamma)
    if lazy:
        score = score.chunk({"time": -1})
    actual = suitability.pit_uniformity(score, 3, distribution=Distribution.gamma)
    assert (actual.ks_statistic.chunks is not None) == lazy
    np.testing.assert_array_equal(actual.ks_statistic, expected.ks_statistic)


def test_xarray_scale_attribute_overrides_the_provenance_record():
    score = _index_output("bounded")
    with xr.set_options(keep_attrs=True):  # the default for arithmetic differs between xarray versions
        converted = (score + 1) / 2
    with pytest.raises(InvalidArgumentError, match=r'set probabilities\.attrs\["output_scale"\] = "probability"'):
        suitability.pit_uniformity(converted, 3, distribution=Distribution.gamma)
    converted.attrs["output_scale"] = "probability"
    suitability.pit_uniformity(converted, 3, distribution=Distribution.gamma)
    contradicted = _index_output("probability").assign_attrs(output_scale="normal")
    with pytest.raises(InvalidArgumentError, match="output_scale='normal'"):
        suitability.pit_uniformity(contradicted, 3, distribution=Distribution.gamma)


def test_xarray_refuses_a_malformed_provenance_record_unless_the_scale_is_declared():
    score = _index_output("probability").assign_attrs({provenance.PROVENANCE_ATTR: "{not json"})
    with pytest.raises(InvalidArgumentError, match=provenance.PROVENANCE_ATTR) as caught:
        suitability.pit_uniformity(score, 3, distribution=Distribution.gamma)
    assert caught.value.argument_name == "probabilities"
    score.attrs["output_scale"] = "probability"
    suitability.pit_uniformity(score, 3, distribution=Distribution.gamma)


def test_scale_is_unchecked_without_metadata():
    score = _index_output("normal")
    suitability.pit_uniformity(score.drop_attrs(), 3, distribution=Distribution.gamma)
    _pit(score.values, 3, distribution=Distribution.gamma)


def test_daily_calendar_scores_only_observed_dates():
    times = pd.date_range("1999-01-01", "2001-03-01", freq="D")
    values = np.full(len(times), 0.6)
    values[(times.month == 2) & (times.day == 29)] = 0.2
    data = xr.DataArray(values, dims="time", coords={"time": times})
    actual = suitability.pit_uniformity(data, 365, distribution=Distribution.normal)
    np.testing.assert_array_equal(actual.n_valid.sel(dayofyear=[59, 60, 61]), [3, 1, 3])
    assert actual.ks_statistic.sel(dayofyear=60).item() == pytest.approx(0.8)
    with pytest.warns(ClimateIndicesWarning, match="exceeds 365"):
        suitability.pit_uniformity(data, 366, distribution=Distribution.normal)


def test_statistic_selection_and_monthly_overlap_warning():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        result = _pit(np.full(24, 0.5), 12, statistics=("ad",))
    assert not any(type(w.message) is ClimateIndicesWarning for w in seen)
    assert any(isinstance(w.message, BetaFeatureWarning) for w in seen)
    assert result.ks_statistic is result.ks_p_value_naive is None
    assert np.isfinite(result.ad_statistic).all()
    with pytest.warns(ClimateIndicesWarning, match="exceeds 12"):
        _pit(np.full(24, 0.5), 13)


# ---- the fitted mass below zero of a Pearson Type III zero mass (#1773) -----------------------------------
# Skew 1 starts the support at loc - 2 * scale = -15, so F(0) = Gamma(4, 1).cdf(3) = 0.353 lies below zero.
_BELOW_ZERO = {"loc": 5.0, "scale": 10.0, "skew": 1.0}
_F_ZERO = scipy.stats.pearson3.cdf(0.0, _BELOW_ZERO["skew"], loc=_BELOW_ZERO["loc"], scale=_BELOW_ZERO["scale"])


def _below_zero_record(zero_handling="classic", p0=0.25, years=40, zeros=10):
    """Monthly values whose positives sit on the quantiles of the fit truncated at zero, with their SPI probabilities.

    Each calendar step holds ``zeros`` exact zeros and ``years - zeros`` values at the ``(j - 1/2) / n`` quantiles of
    the fitted law restricted to positive values, so the conditional PIT above the zero mass is exactly that grid.
    """
    positives = years - zeros
    quantile = _F_ZERO + (1 - _F_ZERO) * (np.arange(positives) + 0.5) / positives
    values = scipy.stats.pearson3.ppf(quantile, _BELOW_ZERO["skew"], loc=_BELOW_ZERO["loc"], scale=_BELOW_ZERO["scale"])
    precipitation = np.zeros((years, 12))
    precipitation[zeros:] = values[:, None]
    flat = precipitation.reshape(-1)
    parameters = {"prob_zero": np.full(12, p0), **{key: np.full(12, value) for key, value in _BELOW_ZERO.items()}}
    probabilities = indices.spi(
        flat,
        1,
        Distribution.pearson,
        START,
        START,
        START + years - 1,
        MONTHLY,
        fitting_params=parameters,
        zero_handling=zero_handling,
        output_scale="probability",
    )
    return probabilities, flat == 0, parameters["prob_zero"], np.full(12, p0 + (1 - p0) * _F_ZERO)


@pytest.mark.parametrize(("dtype", "atol"), [(np.float64, 1e-12), (np.float32, 1e-6)])
@pytest.mark.parametrize("zero_handling", ["classic", "center_of_mass", "mean_zero"])
def test_pearson_pit_conditions_on_the_zero_mass_that_holds_the_fitted_mass_below_zero(zero_handling, dtype, atol):
    probabilities, zero_mask, p0, zero_mass = _below_zero_record(zero_handling)
    result = _pit(
        probabilities.astype(dtype),
        distribution=Distribution.pearson,
        prob_zero=p0,
        zero_mask=zero_mask,
        zero_mass=zero_mass,
    )

    # 30 positives at the (j - 1/2) / 30 quantiles: the PIT (p - m) / (1 - m) is that grid, so K-S is 1 / 60
    np.testing.assert_array_equal(result.n_valid, 30)
    np.testing.assert_allclose(result.zero_share, 0.25)
    np.testing.assert_allclose(result.ks_statistic, 1 / 60, atol=atol)
    grid = (2 * np.arange(1, 31) - 1) / 60
    anderson_darling = -30 - np.sum((2 * np.arange(1, 31) - 1) * (np.log(grid) + np.log1p(-grid[::-1]))) / 30
    np.testing.assert_allclose(result.ad_statistic, anderson_darling, atol=100 * atol)


@pytest.mark.parametrize("zero_handling", ["classic", "center_of_mass", "mean_zero"])
def test_pearson_zero_mass_matches_every_zero_the_transform_marks(zero_handling):
    # the diagnostics' zero_mass is the one the transform scored: classic marks m, the other modes m / 2
    probabilities, zero_mask, _, zero_mass = _below_zero_record(zero_handling)
    marked = probabilities[zero_mask].reshape(-1, 12)
    expected = zero_mass if zero_handling == "classic" else zero_mass / 2
    np.testing.assert_allclose(marked, np.broadcast_to(expected, marked.shape), atol=1e-14)


def test_float32_pearson_zero_mass_accepts_the_zeros_the_transform_marks():
    # the transform evaluates F(0) at the values' dtype, so the diagnostics' zero_mass must too (#1796)
    years = 40
    precipitation = np.random.default_rng(0).gamma(2.0, 0.5, size=(years, 12)).astype(np.float32)
    precipitation[::4] = 0.0
    parameters = {
        name: np.full(12, value, dtype=np.float32)
        for name, value in {"prob_zero": 0.25, "loc": 0.1, "scale": 0.3, "skew": 0.0}.items()
    }
    diagnostics = indices.fit_diagnostics(
        precipitation, 1, Distribution.pearson, START, START, START + years - 1, MONTHLY, parameters
    )
    probabilities = indices.spi(
        precipitation.reshape(-1),
        1,
        Distribution.pearson,
        START,
        START,
        START + years - 1,
        MONTHLY,
        fitting_params=parameters,
        output_scale="probability",
    )
    zero_mask = precipitation.reshape(-1) == 0
    marked = probabilities[zero_mask].reshape(-1, 12)
    np.testing.assert_allclose(marked, np.broadcast_to(diagnostics.zero_mass, marked.shape), atol=1e-14)

    result = _pit(
        probabilities,
        distribution=Distribution.pearson,
        prob_zero=diagnostics.prob_zero,
        zero_mask=zero_mask,
        zero_mass=diagnostics.zero_mass,
    )
    np.testing.assert_array_equal(result.n_valid, 30)


@pytest.mark.parametrize("output_scale", ["probability", "normal"])
def test_pearson_zero_mass_equal_to_prob_zero_is_the_unchanged_pit(output_scale):
    # the support starts at loc - 2 * scale / skew = 5, so F(0) = 0 and m = p0: nothing moves. The transform pins
    # the zero to the support limit there, to 0.0005 of the continuous part on the normal scale
    rng = np.random.default_rng(1773)
    sample = rng.uniform(size=(40 * 12, 3))
    exact_zero = rng.random(sample.shape) < 0.3
    shape = (12, 3, 1)
    parameters = {
        "prob_zero": np.full(shape, 0.3),
        "loc": np.full(shape, 9.0),
        "scale": np.full(shape, 2.0),
        "skew": np.full(shape, 1.0),
    }
    precipitation = np.where(exact_zero, 0.0, scipy.stats.pearson3.ppf(sample, 1.0, loc=9.0, scale=2.0))
    probabilities = indices.spi(
        precipitation[..., None],
        1,
        Distribution.pearson,
        START,
        START,
        START + 39,
        MONTHLY,
        fitting_params=parameters,
        output_scale=output_scale,
    )[..., 0]
    if output_scale == "normal":
        probabilities = scipy.stats.norm.cdf(probabilities)
    pinned = 0.3 + 0.7 * (0.0005 if output_scale == "normal" else 0.0)
    np.testing.assert_allclose(probabilities[exact_zero], pinned, atol=1e-14)
    kwargs = {"prob_zero": np.full((12, 3), 0.3), "zero_mask": exact_zero, "spatial_time_major": True}
    plain = _pit(probabilities, distribution=Distribution.pearson, **kwargs)
    exact = _pit(probabilities, distribution=Distribution.pearson, zero_mass=np.full((12, 3), 0.3), **kwargs)
    np.testing.assert_allclose(exact.ks_statistic, plain.ks_statistic, atol=1e-12)
    np.testing.assert_array_equal(exact.n_valid, plain.n_valid)


@pytest.mark.parametrize("marked", [0.6, 0.3])
def test_pearson_zero_mass_accepts_the_mass_and_half_of_it(marked):
    values = np.full(24, 0.9)
    values[:12] = marked
    mask = np.zeros(24, dtype=bool)
    mask[:12] = True
    result = _pit(
        values,
        distribution=Distribution.pearson,
        prob_zero=np.full(12, 0.4),
        zero_mask=mask,
        zero_mass=np.full(12, 0.6),
    )
    assert (result.zero_share == 0.5).all()


def test_pearson_zero_mass_rejects_a_marked_probability_the_range_check_accepts():
    values = np.full(24, 0.9)
    values[:12] = (
        0.5  # between p0 / 2 and 1 / 2, so the range check on p0 alone accepts it, but it is neither m nor m / 2
    )
    mask = np.zeros(24, dtype=bool)
    mask[:12] = True
    kwargs = {"distribution": Distribution.pearson, "prob_zero": np.full(12, 0.4), "zero_mask": mask}
    assert (_pit(values, **kwargs).zero_share == 0.5).all()
    with pytest.raises(ValueError, match="zero_mask.*incompatible"):
        _pit(values, zero_mass=np.full(12, 0.6), **kwargs)


def test_pearson_zero_mass_rejects_an_unmarked_probability_below_it():
    values = np.full(24, 0.9)
    values[0] = 0.5  # above p0 = 0.4 but below m = 0.6, and no zero is marked to say otherwise
    kwargs = {
        "distribution": Distribution.pearson,
        "prob_zero": np.full(12, 0.4),
        "zero_mask": np.zeros(24, dtype=bool),
    }
    assert _pit(values, **kwargs).n_valid[0] == 2
    with pytest.raises(ValueError, match="unmasked probability is below zero_mass"):
        _pit(values, zero_mass=np.full(12, 0.6), **kwargs)


def test_pearson_zero_mass_of_one_accepts_only_a_marked_one_and_no_unmarked_value():
    values = np.ones(24)
    mask = np.ones(24, dtype=bool)
    kwargs = {"distribution": Distribution.pearson, "prob_zero": np.full(12, 0.4), "zero_mask": mask}
    assert (_pit(values, zero_mass=np.ones(12), **kwargs).n_valid == 0).all()
    with pytest.raises(ValueError, match="strictly below 1"):
        _pit(values, zero_mass=np.ones(12), **{**kwargs, "zero_mask": np.zeros(24, dtype=bool)})


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"distribution": Distribution.gamma}, ValueError, "zero_mass applies only to Pearson"),
        ({"prob_zero": None, "zero_mask": None}, ValueError, "zero_mass needs prob_zero"),
        ({"zero_mass": np.full(12, 0.3)}, InvalidArgumentError, "zero_mass must lie between prob_zero and 1"),
        ({"zero_mass": np.full(11, 0.6)}, InvalidArgumentError, "zero_mass must match"),
        ({"zero_mass": np.full(12, 1.5)}, InvalidArgumentError, "zero_mass must be in"),
    ],
)
def test_zero_mass_argument_validation(kwargs, error, match):
    arguments = {
        "distribution": Distribution.pearson,
        "prob_zero": np.full(12, 0.4),
        "zero_mask": np.zeros(24, dtype=bool),
        "zero_mass": np.full(12, 0.6),
        **kwargs,
    }
    with pytest.raises(error, match=match):
        _pit(np.full(24, 0.9), **arguments)


@pytest.mark.parametrize(
    ("parameters", "marked"),
    [
        # the support starts at -15, so F(0) = 0.35 and the pin window is closed: m alone is a placement
        ({"loc": 5.0, "scale": 10.0, "skew": 1.0}, 0.4),
        # the support starts at 5, so F(0) = 0 and the window is [0.4, 0.40035]: 1/2 lies outside it
        ({"loc": 9.0, "scale": 2.0, "skew": 1.0}, 0.5),
    ],
    ids=["below-zero", "at-or-above-zero"],
)
def test_pearson_zero_mass_rejects_a_marked_probability_outside_the_pin_window(parameters, marked):
    fitted = {"prob_zero": np.full(12, 0.4), **{key: np.full(12, value) for key, value in parameters.items()}}
    zero_mass = _distributions.pearson.zero_mass(fitted)
    values = np.full(24, 0.9)
    values[:12] = marked
    mask = np.zeros(24, dtype=bool)
    mask[:12] = True
    with pytest.raises(ValueError, match="zero_mask.*incompatible"):
        _pit(
            values,
            distribution=Distribution.pearson,
            prob_zero=fitted["prob_zero"],
            zero_mask=mask,
            zero_mass=zero_mass,
        )


def test_pearson_zero_mass_rejects_a_step_that_mixes_the_mass_and_half_of_it():
    # one calendar step, two calibration years: the first marks m, the second m / 2
    values = np.full(24, 0.9)
    values[0], values[12] = 0.6, 0.3
    mask = np.zeros(24, dtype=bool)
    mask[0] = mask[12] = True
    with pytest.raises(ValueError, match="zero_mask.*incompatible"):
        _pit(
            values,
            distribution=Distribution.pearson,
            prob_zero=np.full(12, 0.4),
            zero_mask=mask,
            zero_mass=np.full(12, 0.6),
        )


def test_pearson_zero_mass_rejects_a_missing_mass_where_a_zero_is_marked():
    values = np.full(24, 0.9)
    values[:12] = 0.6
    mask = np.zeros(24, dtype=bool)
    mask[:12] = True
    zero_mass = np.full(12, 0.6)
    zero_mass[0] = np.nan
    with pytest.raises(ValueError, match="zero_mass must be finite where zero_mask marks"):
        _pit(
            values,
            distribution=Distribution.pearson,
            prob_zero=np.full(12, 0.4),
            zero_mask=mask,
            zero_mass=zero_mass,
        )


def test_pearson_zero_mass_accepts_an_unmarked_probability_within_the_comparison_tolerance():
    tolerance = 1e-12 + 2 * float(np.finfo(np.float64).eps)
    values = np.full(24, 0.9)
    kwargs = {
        "distribution": Distribution.pearson,
        "prob_zero": np.full(12, 0.4),
        "zero_mask": np.zeros(24, dtype=bool),
        "zero_mass": np.full(12, 0.6),
    }
    values[0] = 0.6 - 0.5 * tolerance  # below m, but inside the rounding a coarser mass copy can leave
    assert _pit(values, **kwargs).n_valid[0] == 2
    values[0] = 0.6 - 4 * tolerance
    with pytest.raises(ValueError, match="unmasked probability is below zero_mass"):
        _pit(values, **kwargs)


@pytest.mark.parametrize("lazy", [False, True])
def test_xarray_zero_mass_equals_numpy(lazy):
    probabilities, zero_mask, p0, zero_mass = _below_zero_record()
    times = pd.date_range(f"{START}-01-01", periods=probabilities.size, freq="MS")
    steps = {"month": np.arange(1, 13)}
    data = xr.DataArray(probabilities, dims="time", coords={"time": times})
    mask = data.copy(data=zero_mask)
    prob_zero_da = xr.DataArray(p0, dims="month", coords=steps)
    zero_mass_da = xr.DataArray(zero_mass, dims="month", coords=steps)
    if lazy:
        data, mask = data.chunk({"time": -1}), mask.chunk({"time": -1})
        # chunking the calendar-step dimension of the companions must not change the result
        prob_zero_da, zero_mass_da = prob_zero_da.chunk({"month": 4}), zero_mass_da.chunk({"month": 4})
    actual = suitability.pit_uniformity(
        data,
        1,
        distribution=Distribution.pearson,
        prob_zero=prob_zero_da,
        zero_mask=mask,
        zero_mass=zero_mass_da,
    ).compute()
    np.testing.assert_allclose(actual.ks_statistic.values, 1 / 60, atol=1e-12)
    np.testing.assert_array_equal(actual.n_valid.values, 30)


def test_pearson_zero_mass_is_ignored_where_prob_zero_is_zero():
    # a step with no exact zero has no point mass, however much mass the fit holds below zero
    p0 = np.concatenate([np.zeros(6), np.full(6, 0.4)])
    zero_mass = np.concatenate([np.full(6, 0.35), np.full(6, 0.6)])
    values = np.full(24, 0.9)
    values[:6] = 0.5  # above m = 0.35, so the call is accepted whichever mass the p0 = 0 steps take
    kwargs = {"distribution": Distribution.pearson, "prob_zero": p0, "zero_mask": np.zeros(24, dtype=bool)}
    plain = _pit(values, **kwargs)
    with_mass = _pit(values, zero_mass=zero_mass, **kwargs)
    np.testing.assert_allclose(with_mass.ks_statistic[:6], plain.ks_statistic[:6], atol=1e-14)
    np.testing.assert_allclose(with_mass.ks_statistic[:6], 0.5, atol=1e-14)  # the probability 0.5 itself, not 0.23


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("mass", [0.6, 0.3], ids=["m", "m / 2"])
@pytest.mark.parametrize(("offset", "accepted"), [(0.0, True), (0.5, True), (-0.5, True), (4.0, False), (-4.0, False)])
def test_pearson_zero_mass_placement_is_exact_to_the_rounding_of_the_probabilities(dtype, mass, offset, accepted):
    # the marked probability may differ from m or m / 2 by 1e-12 plus two units of the input's rounding, no more
    tolerance = 1e-12 + 2 * float(np.finfo(dtype).eps)
    values = np.full(24, 0.9, dtype=dtype)
    values[:12] = mass + offset * tolerance
    marked = np.zeros(24, dtype=bool)
    marked[:12] = True
    kwargs = {
        "distribution": Distribution.pearson,
        "prob_zero": np.full(12, 0.4),
        "zero_mask": marked,
        "zero_mass": np.full(12, 0.6),
    }
    if accepted:
        assert (_pit(values, **kwargs).zero_share == 0.5).all()
    else:
        with pytest.raises(ValueError, match="zero_mask.*incompatible"):
            _pit(values, **kwargs)


def _spi_probabilities(values, fitted, output_scale="probability"):
    transformed = indices.spi(
        values.reshape(-1),
        1,
        Distribution.pearson,
        START,
        START,
        START + values.shape[0] - 1,
        MONTHLY,
        fitting_params=fitted,
        output_scale=output_scale,
    )
    return transformed if output_scale == "probability" else scipy.stats.norm.cdf(transformed)


@pytest.mark.parametrize("output_scale", ["probability", "normal"])
@pytest.mark.parametrize(
    ("parameters", "mass_range"),
    [
        # the support starts at loc - 2 * scale / skew = 5, above zero: F(0) = 0
        ({"loc": 9.0, "scale": 2.0, "skew": 1.0}, (0.3, 0.3)),
        # the support starts at 0 to rounding: the fitted F(0) of 5e-11 is not the pin at p0
        ({"loc": 8.0, "scale": 10.0, "skew": 2.5}, (0.3 + 1e-12, 0.3 + 1e-8)),
    ],
    ids=["lower-limit-above-zero", "lower-limit-at-zero"],
)
def test_pearson_zero_mass_accepts_a_classic_zero_pinned_to_the_lower_support_limit(
    output_scale, parameters, mass_range
):
    years = 40
    values = np.zeros((years, 12))
    values[10:] = np.linspace(8.0, 40.0, years - 10)[:, None]
    fitted = {"prob_zero": np.full(12, 0.3), **{key: np.full(12, value) for key, value in parameters.items()}}
    zero_mass = _distributions.pearson.zero_mass(fitted)
    assert mass_range[0] <= zero_mass.min() <= zero_mass.max() <= mass_range[1]
    zero_mask = values.reshape(-1) == 0
    result = _pit(
        _spi_probabilities(values, fitted, output_scale),
        distribution=Distribution.pearson,
        prob_zero=fitted["prob_zero"],
        zero_mask=zero_mask,
        zero_mass=zero_mass,
    )
    np.testing.assert_allclose(result.zero_share, 0.25)
    np.testing.assert_array_equal(result.n_valid, 30)


def test_pearson_zero_mass_accepts_a_classic_zero_pinned_to_an_upper_support_limit():
    # the support ends at loc - 2 * scale / skew = -6, below zero: F(0) = 1, so m = 1 and the zeros score 1
    years = 40
    values = np.zeros((years, 12))
    fitted = {
        "prob_zero": np.full(12, 0.3),
        "loc": np.full(12, -10.0),
        "scale": np.full(12, 2.0),
        "skew": np.full(12, -1.0),
    }
    zero_mass = _distributions.pearson.zero_mass(fitted)
    np.testing.assert_array_equal(zero_mass, 1.0)
    result = _pit(
        _spi_probabilities(values, fitted),
        distribution=Distribution.pearson,
        prob_zero=fitted["prob_zero"],
        zero_mask=np.ones(years * 12, dtype=bool),
        zero_mass=zero_mass,
    )
    np.testing.assert_array_equal(result.zero_share, 1.0)
    np.testing.assert_array_equal(result.n_valid, 0)


@pytest.mark.parametrize("window", [{}, {"calibration_year_initial": 105, "calibration_year_final": 120}])
def test_narrow_integer_start_year_tests_the_same_rows(window):
    """The record's last year, 139, does not fit the start year's type."""
    values = np.random.default_rng(0).uniform(size=40 * 12)
    narrow, plain = (
        suitability.pit_uniformity(
            values, 1, distribution=Distribution.normal, periodicity=MONTHLY, data_start_year=start, **window
        )
        for start in (np.int8(100), 100)
    )
    np.testing.assert_array_equal(narrow.ks_statistic, plain.ks_statistic)
    np.testing.assert_array_equal(narrow.n_valid, plain.n_valid)
