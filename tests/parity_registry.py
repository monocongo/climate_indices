"""One parity registry and harness shared by every ported Rust kernel.

Each entry names a Python entry point, the extension module its dispatch lives
behind, the ``climate-indices`` kernels that entry must reach, and the input family
its values are drawn from. ``run_parity`` computes the same entry twice -- once
through the Rust extension behind a recorder, once with the dispatch module's
``_native`` set to None -- and compares the outcomes at the entry's tolerance,
so a test can never pass by comparing Python against Python.

The input families are Hypothesis strategies rather than fixed arrays: a draw
varies the series length, the NaN pattern, the zero runs, an injected extreme
magnitude, and the number of spatial cells. ``SAMPLES`` holds one fixed array per
family for the deterministic case and for ``scripts/native_parity_maxima.py``,
which reports each entry's largest deviation for the tolerance table in
``docs/architecture.md``. Entries derive inputs from these draws: Palmer replaces
gaps and clips precipitation to [5, 300], so its property cases cover lengths and
bounded precipitation variation, not gaps, zero runs, or extreme magnitudes.

The expected kernels are asserted as a subset, not an equality: an entry may
reach another ported kernel on its way (a flood entry that prepares its input
through ``flood.effective_precipitation``), and the coverage test in
``tests/test_native_parity_registry.py`` asserts the registry's union against the
extension's own function list, so a new kernel cannot be added without a entry.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import xarray as xr
from hypothesis import strategies as st

from climate_indices import compound, compute, fire, flood, lmoments, runs
from climate_indices.compound import _bootstrap as compound_bootstrap
from climate_indices.drought import eto, indices, palmer, pm_eto
from climate_indices.fire import _native as fire_native
from climate_indices.flood import _native as flood_native
from tests import conftest

RTOL = conftest.NATIVE_PARITY_RTOL
ATOL = conftest.NATIVE_PARITY_ATOL

# The record every fitting entry is calibrated from: a series that starts in this
# year, a window two years in so the fit has a warm-up, and one that ends a year
# before the record does.
DATA_START_YEAR = 1981

# The extension's non-kernel attributes; every other callable it exposes is a kernel.
NON_KERNELS = frozenset({"__version__", "NonFiniteResultError", "NoConvergenceError"})

MONTHLY = "monthly"
DAILY = "daily"
BLOCK = "block"


@dataclass(frozen=True)
class _Error:
    """A raised exception, captured so both paths can be compared as outcomes."""

    error: type[BaseException]
    message: str


@dataclass(frozen=True)
class Entry:
    """One ported kernel surface: its dispatch module, its run, and its contract."""

    name: str
    family: str
    dispatch: ModuleType
    run: Callable[[np.ndarray], Callable[[], Any]]
    kernels: frozenset[str]
    # Kernels reached when the same surface runs a Spatial Block; None when it matches
    # ``kernels``. The gamma goodness-of-fit spatial branch stays in Python.
    spatial_kernels: frozenset[str] | None = None
    rtol: float = RTOL
    atol: float = ATOL


@dataclass(frozen=True)
class ParityRun:
    """The two outcomes of one entry, the kernels the Rust run reached, and its error."""

    entry: Entry
    rust: Any
    python: Any
    calls: frozenset[str]
    max_absolute: float
    max_relative: float


# ---------------------------------------------------------------------------
# Input families
# ---------------------------------------------------------------------------


def _monthly_years(years: int) -> int:
    return years * 12


def _daily_years(years: int) -> int:
    return years * 365


def _precipitation(rng: np.random.Generator, size: int, zero_fraction: float) -> np.ndarray:
    values = rng.gamma(2.0, 40.0, size=size)
    values[rng.random(size) < zero_fraction] = 0.0
    return values


def _monthly_values(years: int, seed: int, zero_fraction: float, missing_fraction: float, extreme: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = _precipitation(rng, _monthly_years(years), zero_fraction)
    values[rng.random(values.size) < missing_fraction] = np.nan
    if not np.isnan(extreme):
        values[rng.integers(0, values.size)] = extreme
    return values


def _daily_values(years: int, seed: int, zero_fraction: float, missing_fraction: float, extreme: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.gamma(1.5, 8.0, size=_daily_years(years))
    values[rng.random(values.size) < zero_fraction] = 0.0
    values[rng.random(values.size) < missing_fraction] = np.nan
    if not np.isnan(extreme):
        values[rng.integers(0, values.size)] = extreme
    return values


def _block_values(years: int, cells: int, seed: int, zero_fraction: float, missing_fraction: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # a Spatial Block has to be at least 3-D: a 2-D array is read as a flattened series
    values = _precipitation(rng, _monthly_years(years) * cells, zero_fraction).reshape(_monthly_years(years), cells, 1)
    values[rng.random(values.shape) < missing_fraction] = np.nan
    return values


@st.composite
def monthly(draw: st.DrawFn) -> np.ndarray:
    """A monthly series long enough for a 30-year calibration window."""
    return _monthly_values(
        years=draw(st.integers(min_value=34, max_value=38)),
        seed=draw(st.integers(min_value=0, max_value=2**32 - 1)),
        zero_fraction=draw(st.floats(min_value=0.0, max_value=0.4)),
        missing_fraction=draw(st.floats(min_value=0.0, max_value=0.1)),
        extreme=draw(st.sampled_from([1.0, 1e3, 1e6, np.nan])),
    )


@st.composite
def daily(draw: st.DrawFn) -> np.ndarray:
    """A whole number of 365-day years of daily values, long enough for a two-year flood calibration."""
    return _daily_values(
        years=draw(st.integers(min_value=5, max_value=7)),
        seed=draw(st.integers(min_value=0, max_value=2**32 - 1)),
        zero_fraction=draw(st.floats(min_value=0.0, max_value=0.5)),
        missing_fraction=draw(st.floats(min_value=0.0, max_value=0.1)),
        extreme=draw(st.sampled_from([1.0, 1e3, 1e6, np.nan])),
    )


@st.composite
def block(draw: st.DrawFn) -> np.ndarray:
    """A time-major Spatial Block: monthly time on the first axis, a column of cells after it."""
    return _block_values(
        years=draw(st.integers(min_value=34, max_value=38)),
        cells=draw(st.integers(min_value=2, max_value=4)),
        seed=draw(st.integers(min_value=0, max_value=2**32 - 1)),
        zero_fraction=draw(st.floats(min_value=0.0, max_value=0.3)),
        missing_fraction=draw(st.floats(min_value=0.0, max_value=0.1)),
    )


STRATEGIES: dict[str, st.SearchStrategy[np.ndarray]] = {MONTHLY: monthly(), DAILY: daily(), BLOCK: block()}

SAMPLES: dict[str, np.ndarray] = {
    MONTHLY: _monthly_values(35, 20261009, 0.2, 0.02, 1e3),
    DAILY: _daily_values(5, 20261010, 0.3, 0.02, 1e3),
    BLOCK: _block_values(35, 3, 20261011, 0.15, 0.02),
}


# ---------------------------------------------------------------------------
# Derivations: every entry reads one drawn array per family
# ---------------------------------------------------------------------------


def _window(length: int, period_length: int = 12) -> tuple[int, int, int]:
    """The ``(data_start_year, calibration_start, calibration_end)`` window of a drawn series."""
    years = length // period_length
    return DATA_START_YEAR, DATA_START_YEAR + 2, DATA_START_YEAR + years - 1


def _monthly_window(values: np.ndarray) -> tuple[int, int, int]:
    return _window(values.shape[0], 12)


def _pet(values: np.ndarray) -> np.ndarray:
    """A PET series in the same shape as the drawn precipitation it accompanies."""
    return 0.4 * values + 25.0


def _temperatures(values: np.ndarray) -> np.ndarray:
    """Monthly mean temperatures from a drawn precipitation series."""
    return values / 12.0 - 10.0


def _daily_temperature(values: np.ndarray) -> np.ndarray:
    """Daily mean temperatures from a drawn series."""
    return values / 2.0 - 5.0


def _relative_humidity(values: np.ndarray) -> np.ndarray:
    return 20.0 + np.mod(np.nan_to_num(values), 60.0)


def _wind_speed(values: np.ndarray) -> np.ndarray:
    return np.mod(np.nan_to_num(values), 8.0) / 2.0


def _months(values: np.ndarray) -> np.ndarray:
    return np.tile(np.arange(1, 13), values.size // 12 + 1)[: values.size]


# ---------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------

_GAMMA_SPATIAL_KERNELS = frozenset({"gamma_parameters", "gamma_probabilities", "norm_ppf"})
_GAMMA_KERNELS = _GAMMA_SPATIAL_KERNELS | {"gamma_ks_statistics"}
# The L-moment fits feed the kernel's own CDF; the normal transform of SPI's Pearson
# and GLO surfaces is the Python inverse normal, so `norm_ppf` is not among them.
_PEARSON_KERNELS = frozenset({"pearson_parameters", "pearson_cdf"})
_GLO_KERNELS = frozenset({"loglogistic_parameters", "loglogistic_cdf"})
_BETA_KERNELS = frozenset({"beta_parameters", "beta_cdf"})
# SPEI's GEV fit runs in Rust; its CDF stays NumPy, where a Rust block CDF measured slower (#1864).
_GEV_KERNELS = frozenset({"gev_parameters"})
_PALMER_WATER_BALANCE = frozenset({"palmer_water_balance", "palmer_k_prime", "palmer_raw_zindex"})


def _gamma_ks(values: np.ndarray) -> Callable[[], Any]:
    calibration = values.reshape(-1, 12)
    alphas = np.full(12, 2.0)
    betas = np.full(12, 30.0)
    return lambda: compute._gamma_ks_statistics(calibration, alphas, betas)


def _pearson_ks(values: np.ndarray) -> Callable[[], Any]:
    calibration = values.reshape(-1, 12)
    locs = np.full(12, 60.0)
    scales = np.full(12, 30.0)
    skews = np.linspace(-2.0, 2.0, 12)
    return lambda: compute._pearson_ks_statistics(calibration, locs, scales, skews)


def _direct(kernel: str, python: Callable[..., Any], *args: Any) -> Any:
    """Call an undispatched ``kernel`` on its switch's extension, or its Python reference when switched off."""
    extension = conftest.UNDISPATCHED._native
    return python(*args) if extension is None else getattr(extension, kernel)(*args)


def _lmoments_censored(values: np.ndarray) -> Callable[[], Any]:
    calibration = values.reshape(-1, 12)
    return lambda: _direct("samlmu_censored", lmoments.samlmu_censored, calibration, 5.0)


def _fit_censored(values: np.ndarray) -> Callable[[], Any]:
    calibration = values.reshape(-1, 12)
    return lambda: (
        lmoments.fit_censored(calibration, 5.0, "gev"),
        lmoments.fit_censored(calibration, 5.0, "glo"),
    )


def _zero_inflated(values: np.ndarray) -> Callable[[], Any]:
    calibration = values.reshape(-1, 12)

    def run() -> tuple[Any, ...]:
        outcomes = []
        for distribution in ("pe3", "gev", "glo"):
            parameters = _direct("zero_inflated_parameters", lmoments.fit_zero_inflated, calibration, distribution)
            probabilities = _direct(
                "zero_inflated_cdf", lmoments.cdf_zero_inflated, calibration, *parameters, distribution
            )
            outcomes.append((*parameters, probabilities))
        return tuple(outcomes)

    return run


def _spi(values: np.ndarray, distribution: indices.Distribution, **kwargs: Any) -> Callable[[], Any]:
    start, calibration_start, calibration_end = _monthly_window(values)
    spatial = values.ndim > 1
    return lambda: indices.spi(
        values,
        6,
        distribution,
        start,
        calibration_start,
        calibration_end,
        compute.Periodicity.monthly,
        spatial_time_major=spatial,
        **kwargs,
    )


def _spei(values: np.ndarray, distribution: indices.Distribution = indices.Distribution.gamma) -> Callable[[], Any]:
    start, calibration_start, calibration_end = _monthly_window(values)
    return lambda: indices.spei(
        values,
        _pet(values),
        6,
        distribution,
        compute.Periodicity.monthly,
        start,
        calibration_start,
        calibration_end,
    )


def _unit_interval(values: np.ndarray) -> np.ndarray:
    """A drawn series as a bounded one: the exact 0s of the draw stay, and every value past 200 becomes an exact 1."""
    return np.clip(values / 200.0, 0.0, 1.0)


def _beta(values: np.ndarray) -> Callable[[], Any]:
    start, calibration_start, calibration_end = _monthly_window(values)
    bounded = _unit_interval(values)
    return lambda: indices.standardized_index(
        bounded,
        1,
        indices.Distribution.beta,
        start,
        calibration_start,
        calibration_end,
        compute.Periodicity.monthly,
        aggregation="mean",
        spatial_time_major=values.ndim > 1,
    )


def _pnp(values: np.ndarray) -> Callable[[], Any]:
    start, calibration_start, calibration_end = _monthly_window(values)
    return lambda: indices.percentage_of_normal(
        values, 6, start, calibration_start, calibration_end, compute.Periodicity.monthly
    )


def _empirical(values: np.ndarray) -> Callable[[], Any]:
    start, calibration_start, calibration_end = _monthly_window(values)
    signed = values - 50.0
    return lambda: indices.standardized_index(
        signed,
        6,
        indices.Distribution.empirical,
        start,
        calibration_start,
        calibration_end,
        compute.Periodicity.monthly,
        clip_negatives=False,
        spatial_time_major=values.ndim > 1,
    )


def _eddi(values: np.ndarray) -> Callable[[], Any]:
    start, calibration_start, calibration_end = _monthly_window(values)
    return lambda: indices.eddi(
        _pet(values),
        6,
        start,
        calibration_start,
        calibration_end,
        compute.Periodicity.monthly,
        spatial_time_major=values.ndim > 1,
    )


def _runs_identify(values: np.ndarray) -> Callable[[], Any]:
    # Preserve gaps and map daily precipitation to signed index values.
    signed = (values - 12.0) / 8.0
    return lambda: tuple(
        runs.identify_runs(signed, threshold=-1.0, direction=direction, min_duration=2, max_gap=max_gap)
        for direction in ("below", "above")
        for max_gap in (0, 2)
    )


def _pci(values: np.ndarray) -> Callable[[], Any]:
    # a calendar year of rain: the only lengths the entry point accepts, and no NaN
    return lambda: indices.pci(np.nan_to_num(values[:365]))


def _fit_diagnostics(values: np.ndarray) -> Callable[[], Any]:
    start, calibration_start, calibration_end = _monthly_window(values)
    return lambda: compute.fit_diagnostics(
        values, indices.Distribution.gamma, start, calibration_start, calibration_end, compute.Periodicity.monthly
    )


def _thornthwaite(values: np.ndarray) -> Callable[[], Any]:
    start, _, _ = _monthly_window(values)
    return lambda: eto.eto_thornthwaite(_temperatures(values), 40.0, start)


def _hargreaves(values: np.ndarray) -> Callable[[], Any]:
    temperature = _daily_temperature(values)
    return lambda: eto.eto_hargreaves(temperature - 6.0, temperature + 6.0, temperature, 40.0)


def _penman_monteith(values: np.ndarray) -> Callable[[], Any]:
    temperature = _daily_temperature(values)
    return lambda: pm_eto.penman_monteith_eto(
        temperature - 6.0,
        temperature + 6.0,
        40.0,
        100.0,
        2.5,
        # a float64 day of year is what the extension takes; an integer one keeps the Python path
        np.arange(values.size, dtype=float) + 1.0,
        10.0,
        pm_eto.HumidityInputs(rh_min=40.0, rh_max=80.0),
        pm_eto.RadiationInputs(sunshine_hours=9.0),
    )


def _pm_eto_intermediates(values: np.ndarray) -> Callable[[], Any]:
    """The FAO-56 equation itself, over the intermediate chain a caller supplies."""
    net_radiation = 12.0 + np.mod(values, 8.0)
    temperature = _daily_temperature(values)
    wind_2m = 1.5 + np.mod(values, 4.0) / 2.0
    saturation_vp = 1.0 + np.mod(values, 3.0)
    delta = 0.05 + np.mod(values, 2.0) / 10.0
    gamma = 0.06 + np.mod(values, 1.0) / 20.0
    return lambda: pm_eto.pm_eto(
        net_radiation,
        np.zeros(values.size),
        temperature,
        wind_2m,
        saturation_vp,
        saturation_vp - 0.5,
        delta,
        gamma,
    )


def _fire_runs(values: np.ndarray) -> dict[str, Callable[[], Any]]:
    temperature = _daily_temperature(values)
    humidity = _relative_humidity(values)
    wind = _wind_speed(values)
    precipitation = np.mod(np.nan_to_num(values), 20.0)
    months = _months(values)
    return {
        "ffmc": lambda: fire.ffmc(temperature, humidity, wind, precipitation),
        "duff_moisture_code": lambda: fire.duff_moisture_code(temperature, humidity, precipitation, 40.0, months),
        "drought_code": lambda: fire.drought_code(temperature, precipitation, 40.0, months),
        "kbdi": lambda: fire.kbdi(precipitation, temperature, float(np.nansum(precipitation))),
    }


def _fire_behavior_indices(values: np.ndarray) -> Callable[[], Any]:
    """The four derived CFFWIS outputs through the orchestrator, which is where they are computed."""
    temperature = _daily_temperature(values)
    humidity = _relative_humidity(values)
    wind = _wind_speed(values)
    precipitation = np.mod(np.nan_to_num(values), 20.0)
    months = _months(values)
    return lambda: fire.cffwis(
        temperature,
        humidity,
        wind,
        precipitation,
        40.0,
        months,
        outputs=("isi", "bui", "fwi", "dsr"),
    )


def _fire_overwinter_dc(values: np.ndarray) -> Callable[[], Any]:
    """The overwinter start-up DC from a final autumn DC and a winter precipitation total."""
    final_fall_dc = np.mod(np.nan_to_num(values), 600.0)
    overwinter_precipitation = np.mod(np.nan_to_num(values), 250.0)
    return lambda: fire.overwinter_drought_code(final_fall_dc, overwinter_precipitation)


def _flood_precipitation(values: np.ndarray) -> Callable[[], Any]:
    return lambda: flood.effective_precipitation(values, duration=60)


def _all_leap(values: np.ndarray) -> np.ndarray:
    """365-day years in the flood entry points' 366 positional days, Feb 29 the mean of its neighbors."""
    years = values.reshape(-1, 365)
    return np.insert(years, 59, (years[:, 58] + years[:, 59]) / 2.0, axis=1).reshape(-1)


def _flood_runs(values: np.ndarray) -> dict[str, Callable[[], Any]]:
    years = values.size // 365
    # EDI and the flood index read 366 positional days a year, so their PE starts from that layout
    leap = _all_leap(values)
    # the calibration window has to sit inside the record, span at least two complete
    # annual periods, and leave the first year to the PE warm-up
    start, calibration_start, calibration_end = DATA_START_YEAR, DATA_START_YEAR + 2, DATA_START_YEAR + years - 1
    return {
        "pe": _flood_precipitation(values),
        "edi": lambda: flood.edi(
            flood.effective_precipitation(leap, duration=60), start, calibration_start, calibration_end, duration=60
        ),
        "flood_index": lambda: flood.flood_index(
            flood.effective_precipitation(leap, duration=60),
            start,
            calibration_start,
            calibration_end,
            year_start_month=1,
        ),
        "api": lambda: flood.antecedent_precipitation_index(values, 0.9, spin_up=365),
    }


def _palmer_precipitation(values: np.ndarray) -> np.ndarray:
    """Monthly precipitation with a positive floor: the scPDSI calibration needs neither a zero nor a gap."""
    return np.clip(np.nan_to_num(values, nan=0.0), 5.0, 300.0)


def _palmer_pet(values: np.ndarray) -> np.ndarray:
    return 100.0 + 0.1 * _palmer_precipitation(values)


def _pdsi(values: np.ndarray) -> Callable[[], Any]:
    start, calibration_start, calibration_end = _monthly_window(values)
    precipitation = _palmer_precipitation(values)
    return lambda: palmer.pdsi(precipitation, _palmer_pet(values), 4.0, start, calibration_start, calibration_end)


def _scpdsi(values: np.ndarray) -> Callable[[], Any]:
    start, calibration_start, calibration_end = _monthly_window(values)
    precipitation = _palmer_precipitation(values)
    return lambda: palmer.scpdsi(precipitation, _palmer_pet(values), 4.0, start, calibration_start, calibration_end)


def _compound_bootstrap(values: np.ndarray) -> Callable[[], Any]:
    calendar = np.nan_to_num(values).reshape(-1, 12)
    occurrences = calendar >= np.median(calendar, axis=0)
    rows = np.stack((occurrences, np.roll(occurrences, 1, axis=0))).reshape(2, -1)
    time = np.arange("1900-01", np.datetime64("1900-01", "M") + rows.shape[1], dtype="datetime64[M]")
    hazards = compound.AlignedHazards(("A", "B"), time.astype("datetime64[D]"), "monthly", rows, np.ones_like(rows), {})
    return lambda: compound.bootstrap_dependence(hazards, statistic="joint_probability", seed=17)


def _fire_entries() -> Iterator[Entry]:
    sample = SAMPLES[DAILY]
    for name in _fire_runs(sample):
        yield Entry(
            name=f"fire_{name}",
            family=DAILY,
            dispatch=fire_native,
            run=lambda values, key=name: _fire_runs(values)[key],
            kernels=frozenset({name}),
        )
    yield Entry(
        name="fire_behavior_indices",
        family=DAILY,
        dispatch=fire_native,
        run=_fire_behavior_indices,
        kernels=frozenset({"initial_spread_index", "buildup_index", "fwi", "daily_severity_rating"}),
    )
    yield Entry(
        name="fire_overwinter_dc",
        family=DAILY,
        dispatch=fire_native,
        run=_fire_overwinter_dc,
        kernels=frozenset({"overwinter_dc"}),
    )


def _flood_entries() -> Iterator[Entry]:
    sample = SAMPLES[DAILY]
    kernels = {
        "pe": frozenset({"effective_precipitation"}),
        "edi": frozenset({"effective_precipitation", "edi"}),
        "flood_index": frozenset({"effective_precipitation", "flood_index"}),
        "api": frozenset({"antecedent_precipitation_index"}),
    }
    for name in _flood_runs(sample):
        yield Entry(
            name=f"flood_{name}",
            family=DAILY,
            dispatch=flood_native,
            run=lambda values, key=name: _flood_runs(values)[key],
            kernels=kernels[name],
        )


def _aggregation_extremes(values: np.ndarray, scale: int) -> Callable[[], np.ndarray]:
    signed = values.copy() - 50.0
    probes = [1e16, 1, 1, 1, 1, 1, 1, -1e16, 1e308, 1e308, -1e308, -1e308, np.inf, -np.inf, np.nan, -0.0, 5e-324]
    signed[: len(probes)] = np.asarray(probes).reshape((-1,) + (1,) * (values.ndim - 1))
    return lambda: compute.sum_to_scale(signed, scale)


ENTRIES: tuple[Entry, ...] = (
    Entry(
        "aggregation_signed_monthly",
        BLOCK,
        compute,
        lambda values: _aggregation_extremes(values, 3),
        frozenset({"trailing_sum"}),
    ),
    Entry(
        "aggregation_signed_spatial_block",
        BLOCK,
        compute,
        lambda values: _aggregation_extremes(values, 12),
        frozenset({"trailing_sum"}),
    ),
    Entry(
        "aggregation_monthly",
        BLOCK,
        compute,
        lambda values: lambda: compute.sum_to_scale(values, 3),
        frozenset({"trailing_sum"}),
    ),
    Entry(
        "aggregation_spatial_block",
        BLOCK,
        compute,
        lambda values: lambda: compute.sum_to_scale(values, 12),
        frozenset({"trailing_sum"}),
    ),
    Entry(
        "spi_gamma",
        MONTHLY,
        compute,
        lambda values: _spi(values, indices.Distribution.gamma),
        _GAMMA_KERNELS,
        _GAMMA_SPATIAL_KERNELS,
    ),
    Entry(
        "spi_gamma_mean_zero",
        MONTHLY,
        compute,
        lambda values: _spi(values, indices.Distribution.gamma, zero_handling="mean_zero"),
        _GAMMA_KERNELS,
        _GAMMA_SPATIAL_KERNELS,
    ),
    Entry("spi_pearson", MONTHLY, compute, lambda values: _spi(values, indices.Distribution.pearson), _PEARSON_KERNELS),
    Entry("pearson_ks_statistics", MONTHLY, compute, _pearson_ks, frozenset({"pearson_ks_statistics"})),
    Entry("gamma_ks_statistics", MONTHLY, compute, _gamma_ks, frozenset({"gamma_ks_statistics"})),
    Entry(
        "spei_loglogistic",
        MONTHLY,
        compute,
        lambda values: _spei(values, indices.Distribution.loglogistic),
        _GLO_KERNELS,
    ),
    Entry("standardized_index_beta", MONTHLY, compute, _beta, _BETA_KERNELS),
    Entry("standardized_index_beta_spatial_block", BLOCK, compute, _beta, _BETA_KERNELS),
    Entry("spei_gev", MONTHLY, compute, lambda values: _spei(values, indices.Distribution.gev), _GEV_KERNELS),
    Entry(
        "spi_gamma_spatial_block",
        BLOCK,
        compute,
        lambda values: _spi(values, indices.Distribution.gamma),
        _GAMMA_SPATIAL_KERNELS,
    ),
    Entry("spei_gamma", MONTHLY, compute, _spei, _GAMMA_KERNELS, _GAMMA_SPATIAL_KERNELS),
    Entry("lmoments_censored", MONTHLY, conftest.UNDISPATCHED, _lmoments_censored, frozenset({"samlmu_censored"})),
    Entry("fit_censored", MONTHLY, lmoments, _fit_censored, frozenset({"fit_censored"})),
    Entry(
        "zero_inflated",
        MONTHLY,
        conftest.UNDISPATCHED,
        _zero_inflated,
        frozenset({"zero_inflated_parameters", "zero_inflated_cdf"}),
    ),
    Entry("percentage_of_normal", MONTHLY, compute, _pnp, frozenset({"pnp_normals", "pnp_percentages"})),
    Entry("empirical", MONTHLY, compute, _empirical, frozenset({"empirical_transform"})),
    Entry("empirical_spatial_block", BLOCK, compute, _empirical, frozenset({"empirical_transform"})),
    Entry("eddi", MONTHLY, compute, _eddi, frozenset({"tukey_probabilities", "hastings_inverse_normal"})),
    Entry("eddi_spatial_block", BLOCK, compute, _eddi, frozenset({"tukey_probabilities", "hastings_inverse_normal"})),
    Entry("pci", DAILY, compute, _pci, frozenset({"pci"})),
    Entry("runs_identify", DAILY, runs, _runs_identify, frozenset({"identify_runs"})),
    Entry(
        "compound_bootstrap", MONTHLY, compound_bootstrap, _compound_bootstrap, frozenset({"compound_resample_metrics"})
    ),
    Entry(
        "fit_diagnostics", MONTHLY, compute, _fit_diagnostics, frozenset({"gamma_parameters", "gamma_ks_statistics"})
    ),
    Entry("thornthwaite", MONTHLY, eto, _thornthwaite, frozenset({"thornthwaite"})),
    Entry("hargreaves", DAILY, eto, _hargreaves, frozenset({"hargreaves"})),
    Entry("penman_monteith", DAILY, pm_eto, _penman_monteith, frozenset({"fao56_eto"})),
    Entry("pm_eto_intermediates", DAILY, pm_eto, _pm_eto_intermediates, frozenset({"pm_eto"})),
    *_fire_entries(),
    *_flood_entries(),
    Entry("palmer_pdsi", MONTHLY, palmer, _pdsi, _PALMER_WATER_BALANCE | {"palmer_pdi"}),
    Entry(
        "palmer_scpdsi",
        MONTHLY,
        palmer,
        _scpdsi,
        _PALMER_WATER_BALANCE | {"scpdsi_duration_factors", "palmer_wells"},
    ),
)

ENTRIES_BY_NAME: dict[str, Entry] = {entry.name: entry for entry in ENTRIES}
REGISTERED_KERNELS: frozenset[str] = frozenset().union(*(entry.kernels for entry in ENTRIES))


# ---------------------------------------------------------------------------
# Routing: which inputs the documented dispatch sends to Rust, and which stay Python
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoutingCase:
    """One documented dispatch decision: the input, the kernels it must reach, and the ones it must not."""

    name: str
    documented: str
    dispatch: ModuleType
    run: Callable[[], Any]
    expected: frozenset[str] = frozenset()
    forbidden: frozenset[str] = frozenset()


def _routing_cases() -> tuple[RoutingCase, ...]:
    values = SAMPLES[MONTHLY].copy()
    start, calibration_start, calibration_end = _monthly_window(values)
    daily_values = SAMPLES[DAILY].copy()
    fitted = np.nan_to_num(values, nan=0.0)
    overflowing = fitted.reshape(-1, 12).copy()
    # the guard reads the calibration window, so the infinity has to land inside it
    overflowing[2, 3] = np.inf
    oversized = fitted.reshape(-1, 12).copy()
    oversized[2, 3] = 1e101
    strided_rainfall = np.nan_to_num(daily_values[:365])[::-1]
    bounded_block = _unit_interval(values).reshape(-1, 12)
    temperatures = _temperatures(values)
    monthly = values.reshape(-1, 12)
    return (
        RoutingCase(
            "float32",
            "a float32 series is fitted in float32 by NumPy, so it keeps the Python fit",
            compute,
            lambda: compute.gamma_parameters(
                values.astype(np.float32), start, calibration_start, calibration_end, compute.Periodicity.monthly
            ),
            forbidden=frozenset({"gamma_parameters"}),
        ),
        RoutingCase(
            "masked",
            "a masked array is not a plain float64 ndarray, so it keeps the Python path",
            eto,
            lambda: eto.eto_thornthwaite(np.ma.masked_invalid(temperatures), 40.0, start),
            forbidden=frozenset({"thornthwaite"}),
        ),
        RoutingCase(
            "strided",
            "a non-contiguous float64 rainfall series reaches Rust without a pre-dispatch copy",
            compute,
            lambda: indices.pci(strided_rainfall),
            expected=frozenset({"pci"}),
        ),
        RoutingCase(
            "year_varying_parameters",
            "year-varying fitting parameters keep the Python CDF",
            compute,
            lambda: compute.transform_fitted_gamma(
                monthly,
                start,
                calibration_start,
                calibration_end,
                compute.Periodicity.monthly,
                np.full(monthly.shape, 2.0),
                np.full(monthly.shape, 30.0),
            ),
            forbidden=frozenset({"gamma_probabilities"}),
        ),
        RoutingCase(
            "overflowing_lmoment_block",
            "an infinite value in an L-moment block keeps the Python fit",
            compute,
            lambda: compute.pearson_parameters(
                overflowing, start, calibration_start, calibration_end, compute.Periodicity.monthly
            ),
            forbidden=frozenset({"pearson_parameters"}),
        ),
        RoutingCase(
            "oversized_lmoment_block",
            "a finite value above 1e100 in an L-moment block keeps the Python fit",
            compute,
            lambda: compute.pearson_parameters(
                oversized, start, calibration_start, calibration_end, compute.Periodicity.monthly
            ),
            forbidden=frozenset({"pearson_parameters"}),
        ),
        RoutingCase(
            "one_dimensional_series",
            "a one-dimensional series keeps np.convolve: the kernel's singleton pairwise order differs "
            "from it and the kernel is slower at every measured length",
            compute,
            lambda: compute.sum_to_scale(values, 3),
            forbidden=frozenset({"trailing_sum"}),
        ),
        RoutingCase(
            "beta_shape_above_limit",
            "a beta shape above 1000 keeps SciPy's CDF, where the kernel's Cephes arithmetic leaves the 1e-10 contract",
            compute,
            lambda: compute.transform_fitted_beta(
                bounded_block,
                start,
                calibration_start,
                calibration_end,
                compute.Periodicity.monthly,
                np.full(12, 1500.0),
                np.full(12, 1500.0),
            ),
            expected=frozenset({"norm_ppf"}),
            forbidden=frozenset({"beta_cdf"}),
        ),
        RoutingCase(
            "beta_shape_below_floor",
            "a beta shape below 0.05, the lower edge of the grids behind the 1e-10 contract, keeps SciPy's CDF",
            compute,
            lambda: compute.transform_fitted_beta(
                bounded_block,
                start,
                calibration_start,
                calibration_end,
                compute.Periodicity.monthly,
                np.full(12, 0.01),
                np.full(12, 2.0),
            ),
            expected=frozenset({"norm_ppf"}),
            forbidden=frozenset({"beta_cdf"}),
        ),
        RoutingCase(
            "plain_daily_series",
            "a plain float64 daily series reaches Rust",
            eto,
            lambda: eto.eto_hargreaves(
                _daily_temperature(daily_values) - 6.0,
                _daily_temperature(daily_values) + 6.0,
                _daily_temperature(daily_values),
                40.0,
            ),
            expected=frozenset({"hargreaves"}),
        ),
    )


ROUTING: tuple[RoutingCase, ...] = _routing_cases()


# ---------------------------------------------------------------------------
# The harness
# ---------------------------------------------------------------------------


def _outcome(run: Callable[[], Any]) -> Any:
    try:
        return run()
    except Exception as error:  # noqa: BLE001 - the raised outcome is what is compared
        return _Error(type(error), str(error))


def _leaves(value: Any) -> Iterator[Any]:
    """Every numeric leaf of a result: a dataclass, tuple, dict, DataArray, or array."""
    fields = getattr(value, "__dataclass_fields__", None)
    if fields is not None:
        for name in fields:
            yield from _leaves(getattr(value, name))
        return
    if isinstance(value, dict):
        for key in sorted(value):
            yield from _leaves(value[key])
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            yield from _leaves(item)
        return
    if isinstance(value, xr.DataArray):
        yield from _leaves(value.values)
        return
    if value is None:
        return
    if not np.issubdtype(np.asarray(value).dtype, np.number):
        # a distribution enum or a unit name is not a deviation to measure
        return
    yield value


def _numeric_pairs(rust: Any, python: Any) -> Iterator[tuple[float, float]]:
    for rust_leaf, python_leaf in zip(_leaves(rust), _leaves(python), strict=True):
        rust_array = np.asarray(rust_leaf, dtype=float).reshape(-1)
        python_array = np.asarray(python_leaf, dtype=float).reshape(-1)
        for left, right in zip(rust_array, python_array, strict=True):
            yield float(left), float(right)


def parity_errors(rust: Any, python: Any) -> tuple[float, float]:
    """The largest absolute and relative deviation over a Rust/Python outcome pair."""
    max_absolute = 0.0
    max_relative = 0.0
    for left, right in _numeric_pairs(rust, python):
        if np.isnan(left) or np.isnan(right):
            if np.isnan(left) != np.isnan(right):
                max_absolute = max_relative = np.inf
            continue
        difference = abs(left - right)
        if np.isnan(difference):
            # two infinities of the same sign
            continue
        max_absolute = max(max_absolute, difference)
        if right != 0.0:
            max_relative = max(max_relative, difference / abs(right))
    return max_absolute, max_relative


def compared_pairs(rust: Any, python: Any) -> int:
    """Count finite pairs or non-finite mismatches, excluding matching NaNs and infinities."""
    return sum(
        1
        for left, right in _numeric_pairs(rust, python)
        if not ((np.isnan(left) and np.isnan(right)) or (np.isinf(left) and left == right))
    )


def assert_outcomes_parity(entry: Entry, rust: Any, python: Any) -> None:
    """Assert two outcomes of one entry agree: values at its tolerance, errors exactly."""
    if isinstance(python, _Error) or isinstance(rust, _Error):
        assert isinstance(rust, _Error) and isinstance(python, _Error), f"{entry.name}: {rust!r} vs {python!r}"
        assert (rust.error, rust.message) == (python.error, python.message)
        return
    assert entry.rtol == RTOL and entry.atol == ATOL, (
        f"{entry.name} carries a loosened tolerance; compare it explicitly with its recorded evidence"
    )
    conftest.assert_native_parity(rust, python)


def run_parity(monkeypatch: pytest.MonkeyPatch, entry: Entry, values: np.ndarray | None = None) -> ParityRun:
    """Run one entry through the Rust kernels and the Python reference, and compare them."""
    drawn = SAMPLES[entry.family] if values is None else values
    recorder = conftest.NativeRecorder(conftest.import_native())
    # an undispatched entry calls its kernels directly, so the warning policy cannot keep it on Python
    guard = (
        np.errstate(all="ignore")
        if entry.dispatch is conftest.UNDISPATCHED
        else conftest.native_errstate(entry.kernels)
    )
    # the context also restores every dispatch module, so one entry never leaves
    # another entry's module patched to None
    with guard, monkeypatch.context() as patch:
        patch.setattr(entry.dispatch, "_native", recorder)
        rust = _outcome(entry.run(drawn))
        patch.setattr(entry.dispatch, "_native", None)
        python = _outcome(entry.run(drawn))
    calls = frozenset(recorder.calls)
    if values is None:
        # a fixed sample that raises would compare only the error, never a value
        assert not isinstance(rust, _Error), f"{entry.name}'s fixed sample raised {rust!r}"
    assert entry.kernels <= calls, f"{entry.name} did not reach {sorted(entry.kernels - calls)}"
    assert calls <= REGISTERED_KERNELS | entry.kernels, f"{entry.name} reached an unregistered kernel: {calls}"
    assert_outcomes_parity(entry, rust, python)
    max_absolute, max_relative = parity_errors(rust, python)
    return ParityRun(entry, rust, python, calls, max_absolute, max_relative)


def routing_calls(monkeypatch: pytest.MonkeyPatch, case: RoutingCase) -> frozenset[str]:
    """The kernels a routing case reached on its documented path."""
    recorder = conftest.NativeRecorder(conftest.import_native())
    with conftest.native_errstate(), monkeypatch.context() as patch:
        patch.setattr(case.dispatch, "_native", recorder)
        case.run()
    return frozenset(recorder.calls)


def measure(monkeypatch: pytest.MonkeyPatch, entries: tuple[Entry, ...] = ENTRIES) -> list[ParityRun]:
    """Run every entry once and return its measured parity."""
    return [run_parity(monkeypatch, entry) for entry in entries]
