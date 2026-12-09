"""The gamma distribution family (#1832).

Owns the gamma fit (Thom's 1958 closed-form approximation), its native Rust dispatch and gates,
its continuous CDF, PPF, log-density and usability predicate, and the zero-inflated transform.
``compute.gamma_parameters`` delegates the fit to :func:`fit_parameters`, and
``compute.transform_fitted_gamma`` remains a thin public wrapper.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import scipy.special
import scipy.stats

from climate_indices import _native_backend
from climate_indices._calibration_period import resolve_calibration_period
from climate_indices._distributions._mixture import (
    missing_where_zero_mass_undefined,
    mix,
    place_zeros,
    with_finite_masses,
)
from climate_indices._distributions._scale import to_output_scale
from climate_indices.exceptions import DistributionFittingError
from climate_indices.vocabulary import OutputScale, Periodicity, ZeroHandling

__all__ = [
    "cdf",
    "fit_parameters",
    "logpdf",
    "ppf",
    "refit_usable",
    "resolve",
    "transform",
    "usable",
    "validate",
    "zero_mass",
]

_Parameters = dict[str, np.ndarray]


def _as_columns(values: np.ndarray) -> np.ndarray:
    """View a (years, periods, ``*cells``) block as the (years, columns) the Rust kernels take."""
    return values.reshape(values.shape[0], math.prod(values.shape[1:]))


def _per_column(parameter: np.ndarray, values: np.ndarray) -> np.ndarray | None:
    """A float64 fit parameter as one value per (period, cell) column of ``values``, or None."""
    if not _native_backend.plain_float64(parameter):
        return None
    if parameter.ndim == values.ndim:
        if parameter.shape[0] != 1:
            return None
        parameter = parameter[0]
    try:
        broadcasts = np.broadcast_shapes(parameter.shape, values.shape[1:]) == values.shape[1:]
    except ValueError:
        broadcasts = False
    if not broadcasts:
        return None
    return np.broadcast_to(parameter, values.shape[1:]).reshape(-1)


def _native_parameters(calibration_values: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The Rust Thom (1958) closed-form gamma fit, shaped like the NumPy block it mirrors, or None.

    np.nanmean emits an empty-slice warning even when floating-point errors are
    ignored, so when fit warnings are enabled a column with no positive value
    keeps the Python reductions. The warning-free bootstrap can use Rust for
    those columns too, so empty columns cannot change how neighbours are fitted.
    """
    from climate_indices import compute

    native_switch = compute._native
    if native_switch is None or not _native_backend.takes(calibration_values):
        return None
    if compute._FIT_WARNINGS_ENABLED.get() and not np.all(np.any(calibration_values > 0.0, axis=0)):
        return None
    native = _native_backend.kernels(native_switch, "gamma_parameters")
    if native is None:
        return None
    alphas, betas = native.gamma_parameters(_as_columns(calibration_values))
    step_shape = calibration_values.shape[1:]
    return alphas.reshape(step_shape), betas.reshape(step_shape)


def _native_probabilities(
    values: np.ndarray, alphas: np.ndarray, betas: np.ndarray, probabilities_of_zero: np.ndarray
) -> np.ndarray | None:
    """The Rust zero-inflated gamma CDF, or None where the Python implementation runs."""
    from climate_indices import compute

    native_switch = compute._native
    if native_switch is None or not _native_backend.takes(values):
        return None
    alpha_columns = _per_column(alphas, values)
    beta_columns = _per_column(betas, values)
    zero_columns = _per_column(probabilities_of_zero, values)
    if alpha_columns is None or beta_columns is None or zero_columns is None:
        return None
    native = _native_backend.kernels(native_switch, "gamma_probabilities")
    if native is None:
        return None
    probabilities: np.ndarray = native.gamma_probabilities(
        _as_columns(values), alpha_columns, beta_columns, zero_columns
    )
    return probabilities.reshape(values.shape)


def _native_continuous_cdf(values: np.ndarray, alphas: np.ndarray, betas: np.ndarray) -> np.ndarray | None:
    """Continuous gamma CDF through the Rust ``gamma_probabilities`` kernel (with ``p0 = 0``), or None."""
    from climate_indices import compute

    native_switch = compute._native
    if native_switch is None or not _native_backend.takes(values):
        return None
    native = _native_backend.kernels(native_switch, "gamma_probabilities")
    if native is None:
        return None

    if values.ndim == 1 and alphas.ndim == 0 and betas.ndim == 0:
        if not (_native_backend.plain_float64(alphas) and _native_backend.plain_float64(betas)):
            return None
        alpha_val = float(alphas)
        beta_val = float(betas)
        # Rust gamma_cdf already matches SciPy at +inf; only <= 0 or NaN needs guarding against
        # gamma_probabilities's x == 0.0 shortcut.
        if not (alpha_val > 0.0 and beta_val > 0.0):
            return np.full(values.shape, np.nan)
        probs: np.ndarray = native.gamma_probabilities(
            values[:, np.newaxis],
            np.array([alpha_val], dtype=np.float64),
            np.array([beta_val], dtype=np.float64),
            np.zeros(1, dtype=np.float64),
        )[:, 0]
        return probs

    if values.ndim < 2:
        return None
    alpha_columns = _per_column(alphas, values)
    beta_columns = _per_column(betas, values)
    if alpha_columns is None or beta_columns is None:
        return None
    zero_columns = np.zeros(alpha_columns.shape, dtype=np.float64)
    probs_2d: np.ndarray = native.gamma_probabilities(_as_columns(values), alpha_columns, beta_columns, zero_columns)
    # Rust gamma_probabilities returns 0.0 at x == 0.0 even when parameters are <= 0 or NaN;
    # mutate only invalid columns in place on the fresh 2-D buffer before reshaping.
    invalid = ~((alpha_columns > 0.0) & (beta_columns > 0.0))
    if invalid.any():
        probs_2d[:, invalid] = np.nan
    return probs_2d.reshape(values.shape)


def fit_parameters(calibration_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Thom's (1958) closed-form gamma shape and scale estimates over ``calibration_values``."""
    native_fit = _native_parameters(calibration_values)
    if native_fit is not None:
        return native_fit

    from climate_indices import compute

    means = compute._nanmean_axis0(calibration_values)
    log_means = np.log(means)
    logs = np.log(calibration_values)
    mean_logs = compute._nanmean_axis0(logs)
    a = log_means - mean_logs
    alphas: np.ndarray = (1 + np.sqrt(1 + 4 * a / 3)) / (4 * a)
    betas: np.ndarray = means / alphas
    return alphas, betas


def validate(values: np.ndarray, params: dict[str, Any]) -> None:
    """Validate gamma's supplied zero mass and broadcastable shape pair.

    A stray ``prob_one`` on a gamma fit stays ignored rather than newly rejected (``api-changes.md``).
    """
    from climate_indices import compute

    supplied_prob_zero = params.get("prob_zero")
    if supplied_prob_zero is not None:
        compute._validate_probability_mass(values, supplied_prob_zero, "prob_zero")
    alphas, betas = params.get("alpha"), params.get("beta")
    if alphas is not None or betas is not None:
        compute._validate_broadcastable_parameters(values.shape, (("alpha", alphas), ("beta", betas)))


def resolve(
    values: np.ndarray,
    params: dict[str, Any],
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
) -> tuple[_Parameters, np.ndarray | None]:
    """Fit or take the gamma parameters, resolving the probability of zero."""
    from climate_indices import compute

    # a mask is a missing marker, as the gamma transform treats it
    if np.ma.isMaskedArray(values):
        values = np.ma.filled(values.astype(float), np.nan)
    alphas = params.get("alpha")
    betas = params.get("beta")
    if alphas is None or betas is None:
        alphas, betas = compute.gamma_parameters(
            values, data_start_year, calibration_start_year, calibration_end_year, periodicity
        )

    probabilities_of_zero = params.get("prob_zero")
    if probabilities_of_zero is None:
        period = resolve_calibration_period(
            data_start_year, values.shape[0], calibration_start_year, calibration_end_year, policy="clamp"
        )
        probabilities_of_zero = compute._calibration_probabilities_of_zero(values[period.rows, ...])

    return {"alpha": alphas, "beta": betas, "prob_zero": probabilities_of_zero}, None


def transform(
    _fitted: Any,
    values: np.ndarray,
    parameters: _Parameters,
    _sample: np.ndarray | None,
    output_scale: OutputScale,
    zero_handling: ZeroHandling,
) -> np.ndarray:
    """Apply the gamma CDF, zero mass, and requested output scale."""
    from climate_indices import compute

    alphas = parameters["alpha"]
    betas = parameters["beta"]
    probabilities_of_zero = parameters["prob_zero"]

    # a step whose mass is 1 (every calibration value zero) has no gamma fit, and a
    # step without calibration data (or a supplied NaN) has no defined zero mass:
    # both transform their non-zero values as with none, and their zeros are NaN below
    all_zero_steps = probabilities_of_zero >= 1.0
    undefined_zero_mass = np.isnan(probabilities_of_zero)

    # If a time step has all zeros (probability of zero is 1.0), the resulting SPI
    # would be +infinity (extreme wetness) which is incorrect for a dry region.
    # We set probability_of_zero to 0.0 for these time steps, which means:
    #   - gamma_parameters() will return NaN (since all values become NaN after
    #     zero replacement)
    #   - gamma.cdf() will return NaN
    #   - gamma_probabilities[zero_mask] = 0.0 forces these to 0.0
    #   - Final probability = 0.0 + (1.0 * 0.0) = 0.0
    #   - norm.ppf(0.0) = -infinity (extreme drought)
    # This is the correct interpretation: a location with 100% zero precipitation
    # in the historical record is in extreme drought, not extreme wetness.
    probabilities_of_zero = np.where(all_zero_steps | undefined_zero_mass, 0.0, probabilities_of_zero)

    # the Rust kernel computes the same zero-inflated CDF when it can take the inputs
    probabilities = _native_probabilities(values, alphas, betas, probabilities_of_zero)
    if probabilities is None:
        # Replace zeros with NaNs for the CDF (zeros are excluded from the gamma fit)
        # and get mask of zero positions for later probability calculations
        zero_mask, values_for_fitting = compute._replace_zeros_with_nan(values)

        # find the gamma probability values using the gamma CDF
        try:
            gamma_probabilities = scipy.stats.gamma.cdf(values_for_fitting, a=alphas, scale=betas)
        except (ValueError, RuntimeError, FloatingPointError) as e:
            raise DistributionFittingError(
                f"Gamma distribution CDF computation failed: {e}",
                distribution_name="gamma",
                input_shape=values_for_fitting.shape,
                parameters={
                    "alphas": compute._summarize_array(alphas, "alphas"),
                    "betas": compute._summarize_array(betas, "betas"),
                    "values": compute._summarize_array(values_for_fitting, "values"),
                },
                suggestion="Try using pearson3 distribution instead",
                underlying_error=e,
            ) from e

        # where the input values were zero the CDF will have returned NaN, but since
        # we're treating zeros as a separate probability mass we should treat the
        # gamma probability for zeros as 0.0
        gamma_probabilities[zero_mask] = 0.0

        probabilities = mix(probabilities_of_zero, gamma_probabilities)

    # the fitted probability is the result on the probability and bounded scales; on the normal
    # scale it is the value at which a normal distribution's quantile function reaches it
    scaled = to_output_scale(
        probabilities,
        output_scale,
        inverse_normal="native",
        native=compute._native,
        on_error=compute._ppf_failure(
            "gamma",
            "gamma",
            probabilities,
            {"alphas": alphas, "betas": betas},
            "Try using pearson3 distribution instead",
        ),
    )
    if zero_handling != "classic" or np.any(undefined_zero_mass):
        # a negative value is below every zero, so it is placed with them
        placement_mask = values <= 0.0
        scaled = place_zeros(scaled, placement_mask, probabilities_of_zero, zero_handling, output_scale)
        scaled = missing_where_zero_mass_undefined(scaled, placement_mask, undefined_zero_mass)
    return scaled


def cdf(values: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    """Continuous gamma CDF, using the Rust kernel when the native gate allows."""
    alphas = np.asarray(parameters["alpha"])
    betas = np.asarray(parameters["beta"])
    native = _native_continuous_cdf(values, alphas, betas)
    if native is not None:
        return native
    # Diagnostics call the CDF once per series with float64 scalar parameters.
    # Avoid the distribution wrapper on that path and keep the caller's NumPy error policy.
    if values.ndim == 1 and alphas.ndim == betas.ndim == 0 and alphas.dtype == betas.dtype == np.float64:
        alpha, beta = float(alphas), float(betas)
        if 0.0 < alpha < math.inf and 0.0 < beta < math.inf:
            scaled = values.astype(float, copy=False) / beta
            np.maximum(scaled, 0.0, out=scaled)
            probability: np.ndarray = scipy.special.gammainc(alpha, scaled)
            return probability
    result: np.ndarray = scipy.stats.gamma.cdf(values, a=alphas, scale=betas)
    return result


def ppf(u: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    """Continuous gamma quantile function."""
    with np.errstate(all="ignore"):
        quantile: np.ndarray = scipy.stats.gamma.ppf(u, a=parameters["alpha"], scale=parameters["beta"])
    return quantile


def logpdf(values: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    """Continuous gamma log-density."""
    with np.errstate(all="ignore"):
        density: np.ndarray = scipy.stats.gamma.logpdf(values, a=parameters["alpha"], scale=parameters["beta"])
    return density


def _continuous_usable(parameters: Mapping[str, np.ndarray]) -> np.ndarray:
    alphas, betas = parameters["alpha"], parameters["beta"]
    result: np.ndarray = np.isfinite(alphas) & np.isfinite(betas) & (alphas > 0) & (betas > 0)
    return result


#: Continuous gamma parameters usable and zero mass finite (matches ``Family.masses`` in ``_distributions``).
usable = with_finite_masses(_continuous_usable, ("prob_zero",))


def refit_usable(draws: np.ndarray, _parameters: Mapping[str, np.ndarray]) -> np.ndarray:
    """Thom's fit is undefined for a constant positive sample; roundoff can leave a finite shape."""
    positive = draws > 0.0
    result: np.ndarray = draws.max(axis=0, where=positive, initial=-np.inf) > draws.min(
        axis=0, where=positive, initial=np.inf
    )
    return result


def zero_mass(parameters: Mapping[str, np.ndarray], _dtype: np.typing.DTypeLike = np.float64) -> np.ndarray:
    """The gamma zero mass is ``prob_zero``, copied so diagnostics fields share no buffer."""
    return parameters["prob_zero"].copy()
