# Type stub for the optional Rust extension built from crates/climate-py.
# The extension is absent from pure-Python installs; climate_indices._native_backend
# imports it inside try/except ImportError, and every family then falls back to its
# Python implementation. Every
# float64 array must be a float64 ndarray, every validity mask a bool ndarray,
# and every index array an int64 ndarray; other dtypes raise TypeError.

import numpy as np
import numpy.typing as npt

__version__: str

# Flat arrays: cell, start, end, duration, magnitude, intensity, peak_value,
# peak_index, interarrival. Integer metrics are int64; other metrics are float64.
def identify_runs(
    values: npt.NDArray[np.float64],
    threshold: float,
    direction: str,
    min_duration: int,
    max_gap: int,
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
]: ...

class NonFiniteResultError(ValueError):
    """A recurrence step produced a non-finite value from finite inputs.

    The Python driver raises ``InvalidArgumentError`` for this;
    ``climate_indices._native_backend`` translates it, so a caller never sees
    this type.
    """

class NoConvergenceError(ValueError):
    """A Palmer calibration stage could not produce a usable value.

    The message is the Python one; ``climate_indices._native_backend`` raises
    ``ConvergenceError`` for it, so a caller never sees this type.
    """

def compound_resample_metrics(
    rows: npt.NDArray[np.bool_],
    paired_years: npt.NDArray[np.int64],
    null_years: npt.NDArray[np.int64],
    statistic: str,
    groupby: str,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

# Spatial Block reduction order; a series uses a singleton cell axis.
def trailing_sum(values: npt.NDArray[np.float64], scale: int) -> npt.NDArray[np.float64]: ...
def gamma_parameters(
    calibration: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
def gamma_probabilities(
    values: npt.NDArray[np.float64],
    alphas: npt.NDArray[np.float64],
    betas: npt.NDArray[np.float64],
    probabilities_of_zero: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...
def gamma_ks_statistics(
    values: npt.NDArray[np.float64],
    alphas: npt.NDArray[np.float64],
    betas: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...
def pnp_normals(
    calibration: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...
def pnp_percentages(
    scale_sums: npt.NDArray[np.float64],
    normals: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...
def pci(rainfall: npt.NDArray[np.float64]) -> float: ...

# L-moment helpers of climate_indices.lmoments, which dispatch to these kernels for plain
# float64 ndarrays: samlmu_censored, fit_censored, fit_zero_inflated and cdf_zero_inflated.
# Blocks are (time, cells); distribution is "pe3", "gev" or "glo" ("gev" or "glo" for
# fit_censored).
def samlmu_censored(values: npt.NDArray[np.float64], threshold: float) -> npt.NDArray[np.float64]: ...
def fit_censored(
    values: npt.NDArray[np.float64],
    threshold: float,
    distribution: str,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]: ...
def zero_inflated_parameters(
    values: npt.NDArray[np.float64],
    distribution: str,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]: ...
def zero_inflated_cdf(
    values: npt.NDArray[np.float64],
    probabilities_of_zero: npt.NDArray[np.float64],
    locs: npt.NDArray[np.float64],
    scales: npt.NDArray[np.float64],
    shapes: npt.NDArray[np.float64],
    distribution: str,
) -> npt.NDArray[np.float64]: ...
def pearson_parameters(
    calibration: npt.NDArray[np.float64],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
]: ...
def pearson_cdf(
    values: npt.NDArray[np.float64],
    skews: npt.NDArray[np.float64],
    locs: npt.NDArray[np.float64],
    scales: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...
def pearson_ks_statistics(
    values: npt.NDArray[np.float64],
    skews: npt.NDArray[np.float64],
    locs: npt.NDArray[np.float64],
    scales: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...
def loglogistic_parameters(
    calibration: npt.NDArray[np.float64],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
]: ...
def loglogistic_cdf(
    values: npt.NDArray[np.float64],
    locs: npt.NDArray[np.float64],
    scales: npt.NDArray[np.float64],
    shapes: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...
def beta_parameters(
    calibration: npt.NDArray[np.float64],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]: ...
def beta_cdf(
    values: npt.NDArray[np.float64],
    alphas: npt.NDArray[np.float64],
    betas: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...
def gev_parameters(
    calibration: npt.NDArray[np.float64],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
]: ...
def empirical_transform(
    calibration: npt.NDArray[np.float64], values: npt.NDArray[np.float64], normal: bool
) -> npt.NDArray[np.float64]: ...
def norm_ppf(probabilities: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
def thornthwaite(
    monthly_temps_celsius: npt.NDArray[np.float64],
    latitude_radians: npt.NDArray[np.float64],
    leap_years: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float64]: ...
def hargreaves(
    daily_tmin_celsius: npt.NDArray[np.float64],
    daily_tmax_celsius: npt.NDArray[np.float64],
    daily_tmean_celsius: npt.NDArray[np.float64],
    latitude_radians: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...
def pm_eto(
    net_radiation: float | npt.NDArray[np.float64],
    soil_heat_flux: float | npt.NDArray[np.float64],
    temperature_celsius: float | npt.NDArray[np.float64],
    wind_speed_2m: float | npt.NDArray[np.float64],
    saturation_vp: float | npt.NDArray[np.float64],
    actual_vp: float | npt.NDArray[np.float64],
    delta: float | npt.NDArray[np.float64],
    gamma: float | npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...
def fao56_eto(
    daily_tmin_celsius: float | npt.NDArray[np.float64],
    daily_tmax_celsius: float | npt.NDArray[np.float64],
    latitude_degrees: float | npt.NDArray[np.float64],
    elevation_m: float | npt.NDArray[np.float64],
    wind_speed_m_s: float | npt.NDArray[np.float64],
    wind_speed_height_m: float | npt.NDArray[np.float64],
    day_of_year: float | npt.NDArray[np.float64],
    soil_heat_flux_mj_m2_day: float | npt.NDArray[np.float64],
    albedo: float | npt.NDArray[np.float64],
    humidity_variant: int,
    tdew_celsius: float | npt.NDArray[np.float64] | None,
    rh_min: float | npt.NDArray[np.float64] | None,
    rh_max: float | npt.NDArray[np.float64] | None,
    rh_mean: float | npt.NDArray[np.float64] | None,
    radiation_variant: int,
    solar_radiation_mj_m2_day: float | npt.NDArray[np.float64] | None,
    sunshine_hours: float | npt.NDArray[np.float64] | None,
    coastal: bool,
) -> npt.NDArray[np.float64]: ...
def tukey_probabilities(
    climatology: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    pads: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...
def hastings_inverse_normal(probabilities: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
def ffmc(
    temperature_celsius: npt.NDArray[np.float64],
    relative_humidity_percent: npt.NDArray[np.float64],
    wind_speed_kilometers_per_hour: npt.NDArray[np.float64],
    precipitation_mm: npt.NDArray[np.float64],
    initial_ffmc: npt.NDArray[np.float64],
    weather_valid: npt.NDArray[np.bool_],
    static_valid: npt.NDArray[np.bool_],
    in_season: npt.NDArray[np.bool_] | None,
    trailing_gap_days: npt.NDArray[np.int64],
    spin_up: int,
    nan_policy: str,
    max_gap_days: int,
    record: bool,
) -> tuple[
    npt.NDArray[np.float64] | None,
    npt.NDArray[np.float64],
    npt.NDArray[np.int64] | None,
]: ...
def duff_moisture_code(
    temperature_celsius: npt.NDArray[np.float64],
    relative_humidity_percent: npt.NDArray[np.float64],
    precipitation_mm: npt.NDArray[np.float64],
    day_length_table: npt.NDArray[np.float64],
    months: npt.NDArray[np.int64],
    day_length_band: npt.NDArray[np.int64],
    initial_dmc: npt.NDArray[np.float64],
    weather_valid: npt.NDArray[np.bool_],
    static_valid: npt.NDArray[np.bool_],
    in_season: npt.NDArray[np.bool_] | None,
    trailing_gap_days: npt.NDArray[np.int64],
    spin_up: int,
    nan_policy: str,
    max_gap_days: int,
    record: bool,
) -> tuple[
    npt.NDArray[np.float64] | None,
    npt.NDArray[np.float64],
    npt.NDArray[np.int64] | None,
]: ...
def drought_code(
    temperature_celsius: npt.NDArray[np.float64],
    precipitation_mm: npt.NDArray[np.float64],
    day_length_table: npt.NDArray[np.float64],
    months: npt.NDArray[np.int64],
    day_length_band: npt.NDArray[np.int64],
    initial_dc: npt.NDArray[np.float64],
    weather_valid: npt.NDArray[np.bool_],
    static_valid: npt.NDArray[np.bool_],
    in_season: npt.NDArray[np.bool_] | None,
    trailing_gap_days: npt.NDArray[np.int64],
    spin_up: int,
    nan_policy: str,
    max_gap_days: int,
    record: bool,
) -> tuple[
    npt.NDArray[np.float64] | None,
    npt.NDArray[np.float64],
    npt.NDArray[np.int64] | None,
]: ...
def kbdi(
    precipitation_mm: npt.NDArray[np.float64],
    maximum_temperature_celsius: npt.NDArray[np.float64],
    mean_annual_precipitation_mm: npt.NDArray[np.float64],
    initial_kbdi: npt.NDArray[np.float64],
    initial_wet_spell_precipitation: npt.NDArray[np.float64],
    weather_valid: npt.NDArray[np.bool_],
    static_valid: npt.NDArray[np.bool_],
    in_season: npt.NDArray[np.bool_] | None,
    trailing_gap_days: npt.NDArray[np.int64],
    spin_up: int,
    nan_policy: str,
    max_gap_days: int,
    record: bool,
) -> tuple[
    npt.NDArray[np.float64] | None,
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64] | None,
]: ...
def initial_spread_index(
    ffmc: npt.NDArray[np.float64],
    wind_speed_kilometers_per_hour: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...
def buildup_index(
    dmc: npt.NDArray[np.float64],
    dc: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...
def fwi(
    isi: npt.NDArray[np.float64],
    bui: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...
def daily_severity_rating(fwi: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
def overwinter_dc(
    final_fall_dc: npt.NDArray[np.float64],
    overwinter_precipitation_mm: npt.NDArray[np.float64],
    carry_over_fraction: float,
    wetting_efficiency: float,
) -> npt.NDArray[np.float64]: ...
def effective_precipitation(precipitation_mm: npt.NDArray[np.float64], duration: int) -> npt.NDArray[np.float64]: ...
def edi(
    years: npt.NDArray[np.float64],
    calibration_start: int,
    calibration_end: int,
) -> npt.NDArray[np.float64]: ...
def flood_index(
    pe: npt.NDArray[np.float64],
    first_start: int,
    calibration_years: int,
) -> npt.NDArray[np.float64]: ...
def antecedent_precipitation_index(
    precipitation_mm: npt.NDArray[np.float64],
    k: float,
    initial_api: npt.NDArray[np.float64],
    weather_valid: npt.NDArray[np.bool_],
    static_valid: npt.NDArray[np.bool_],
    trailing_gap_days: npt.NDArray[np.int64],
    spin_up: int,
    nan_policy: str,
    max_gap_days: int,
    record: bool,
) -> tuple[
    npt.NDArray[np.float64] | None,
    npt.NDArray[np.float64],
    npt.NDArray[np.int64] | None,
]: ...

_F64 = npt.NDArray[np.float64]

def palmer_water_balance(
    precips: _F64,
    pet: _F64,
    awc: _F64,
    calibration_year_initial_idx: int,
    calibration_year_final_idx: int,
) -> tuple[
    tuple[_F64, _F64, _F64, _F64, _F64, _F64, _F64, _F64, _F64],
    tuple[_F64, _F64, _F64, _F64, _F64, _F64, _F64, _F64, _F64],
]: ...
def palmer_k_prime(
    precips: _F64,
    pet: _F64,
    prdat: _F64,
    spdat: _F64,
    pldat: _F64,
    alpha: _F64,
    beta: _F64,
    gamma: _F64,
    delta: _F64,
    trat: _F64,
    calibration_year_initial_idx: int,
    calibration_year_final_idx: int,
) -> tuple[_F64, _F64]: ...
def palmer_raw_zindex(
    precips: _F64,
    pet: _F64,
    prdat: _F64,
    spdat: _F64,
    pldat: _F64,
    alpha: _F64,
    beta: _F64,
    gamma: _F64,
    delta: _F64,
    ak: _F64,
) -> _F64: ...
def palmer_pdi(z: _F64, wetm: float, wetb: float, drym: float, dryb: float) -> tuple[_F64, _F64, _F64]: ...
def palmer_wells(
    z: _F64,
    wetm: float,
    wetb: float,
    drym: float,
    dryb: float,
    wet_denominator: float,
    dry_denominator: float,
    wetc: float,
    dryc: float,
    dry_spell_c: float,
) -> tuple[_F64, _F64, _F64]: ...
def scpdsi_duration_factors(z: _F64, sign: int) -> tuple[float, float]: ...
