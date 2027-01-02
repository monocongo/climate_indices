"""The Pearson Type III distribution family (#1832).

Owns the L-moment fit and its native Rust dispatch and gates, the zero-inflated transform with its support-limit
and trace masks, the continuous CDF, PPF, log-density and usability predicate, the zero mass
``m = p0 + (1 - p0) F(0)`` (ADR-0015, decision 10) and the fraction of valid values a fit loses.
``compute.pearson_parameters`` delegates the fit to :func:`fit_parameters`, and
``compute.transform_fitted_pearson`` remains a thin public wrapper. The Pearson-to-gamma fall back is policy shared
with the other families and stays in ``compute``. :func:`fit_columns` is SPAI's pooled fit of the continuous part
alone, with its own fall back to the normal distribution.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import scipy.stats

from climate_indices import _native_backend, lmoments, utils
from climate_indices._distributions import normal
from climate_indices._distributions._mixture import mix, place_zeros, with_finite_masses
from climate_indices._distributions._scale import to_output_scale
from climate_indices.exceptions import (
    DistributionFittingError,
    InsufficientDataError,
    PearsonFittingError,
)
from climate_indices.logging_config import get_logger
from climate_indices.vocabulary import OutputScale, Periodicity, ZeroHandling

__all__ = [
    "MIN_NON_ZERO_VALUES_FOR_PEARSON",
    "TRACE_LIMIT",
    "calculate_time_step_params",
    "cdf",
    "fit_columns",
    "fit_parameters",
    "fit_spatial",
    "logpdf",
    "lost_valid_fraction",
    "minimum_possible",
    "ppf",
    "resolve",
    "transform",
    "usable",
    "zero_mass",
]

_Parameters = dict[str, np.ndarray]

_logger = get_logger(__name__)

#: Minimum number of non-zero values required for the L-moment fit of one calendar step.
MIN_NON_ZERO_VALUES_FOR_PEARSON = 4

#: A value below this is a zero or trace value: the transform scores it inside the zero mass or pins it, and the
#: normal scale pins a value at the support limit to it. ``1 - TRACE_LIMIT`` is the upper pin, kept as the
#: literal ``0.9995`` the transform has always used.
TRACE_LIMIT = 0.0005
_UPPER_PIN = 0.9995

#: The largest skew with a finite square. Far above it (about 1e162) the CDF's gamma shape, ``(2 / skew)**2``,
#: underflows to zero and the CDF is NaN inside the support.
_MAX_ABS_SKEW = np.sqrt(np.finfo(np.float64).max)

_as_columns = _native_backend.as_columns
_per_column = _native_backend.per_column


def _native_parameters(
    calibration_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int] | None:
    """The Rust Pearson Type III fit, shaped like the NumPy block it mirrors, or None.

    :return: probability of zero, loc, scale, and skew shaped (time_steps, ``*cells``),
        and the count of (time step, cell) fits that failed; None where the Python
        fit runs
    """
    from climate_indices import compute

    if not compute._native_lmoment_input(calibration_values):
        return None
    native = _native_backend.kernels(compute._native, "pearson_parameters")
    if native is None:
        return None
    probabilities_of_zero, locs, scales, skews, valid = native.pearson_parameters(_as_columns(calibration_values))
    step_shape = calibration_values.shape[1:]
    return (
        probabilities_of_zero.reshape(step_shape),
        locs.reshape(step_shape),
        scales.reshape(step_shape),
        skews.reshape(step_shape),
        int(np.count_nonzero(~valid)),
    )


def _native_cdf(values: np.ndarray, skew: np.ndarray, loc: np.ndarray, scale: np.ndarray) -> np.ndarray | None:
    """The Rust ``scipy.stats.pearson3.cdf``, or None where the Python implementation runs."""
    from climate_indices import compute

    if values.ndim < 2 or not compute._native_float64(values):
        return None
    skew_columns = _per_column(skew, values)
    loc_columns = _per_column(loc, values)
    scale_columns = _per_column(scale, values)
    if skew_columns is None or loc_columns is None or scale_columns is None:
        return None
    native = _native_backend.kernels(compute._native, "pearson_cdf")
    if native is None:
        return None
    probabilities: np.ndarray = native.pearson_cdf(_as_columns(values), skew_columns, loc_columns, scale_columns)
    return probabilities.reshape(values.shape)


def calculate_time_step_params(time_step_values: np.ndarray) -> tuple[float, float, float, float]:
    """
    Calculate Pearson Type III parameters from the non-zero values.

    The zero mass uses all non-missing values, separately from the L-moment fit.

    :param time_step_values: Array of values for a specific time step (e.g., all January values)
    :return: Tuple of (probability_of_zero, loc, scale, skew)
    :raises InsufficientDataError: When there are too few non-zero values
    :raises PearsonFittingError: When L-moments computation fails
    """
    # a mask is a missing marker here, as it is in the cell-axis fit
    if np.ma.isMaskedArray(time_step_values):
        time_step_values = np.ma.filled(time_step_values.astype(float), np.nan)

    number_of_zeros, number_of_non_missing = utils.count_zeros_and_non_missings(time_step_values)
    non_zero_count = number_of_non_missing - number_of_zeros

    if non_zero_count < MIN_NON_ZERO_VALUES_FOR_PEARSON:
        message = (
            f"Insufficient non-zero values for Pearson fitting: "
            f"{non_zero_count} values (minimum {MIN_NON_ZERO_VALUES_FOR_PEARSON} required). "
            f"Consider using Gamma distribution for areas with extensive zero precipitation."
        )
        raise InsufficientDataError(
            message=message, non_zero_count=non_zero_count, required_count=MIN_NON_ZERO_VALUES_FOR_PEARSON
        )

    probability_of_zero = number_of_zeros / number_of_non_missing if number_of_zeros > 0 else 0.0

    # At this point we know non_zero_count >= MIN_NON_ZERO_VALUES_FOR_PEARSON
    try:
        params = lmoments.fit(time_step_values[time_step_values != 0])
        return probability_of_zero, params["loc"], params["scale"], params["skew"]
    except ValueError as e:
        message = f"L-moments fitting failed: {e}. Consider using Gamma distribution for this dataset."
        raise PearsonFittingError(message, underlying_error=e) from e


def fit_spatial(
    calibration_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Fit every (time step, cell) of a (years, time_steps, ``*cells``) block at once.

    The cell-axis counterpart of the per-time-step loop in :func:`fit_parameters`:
    the L-moment fit runs once across every cell, and a cell whose sample fails
    either the minimum-non-zero guard or the L-moment validity check gets the same
    zeroed-parameter fallback the single-series path applies.

    :param calibration_values: calibration data with shape (years, time_steps, ``*cells``)
    :return: four parameter arrays shaped (time_steps, ``*cells``) and the count of
        failed (time step, cell) fits
    """
    # Zeros contribute only to the point mass, not to the continuous component.
    nonzero_values = np.where(calibration_values == 0, np.nan, calibration_values)
    if np.ma.isMaskedArray(calibration_values):
        nonzero_values[np.ma.getmaskarray(calibration_values)] = np.nan
    locs, scales, skews, valid = lmoments.fit_spatial(nonzero_values)

    number_of_zeros = np.count_nonzero(calibration_values == 0, axis=0)
    number_of_non_missing = np.count_nonzero(~np.isnan(calibration_values), axis=0)
    non_zero_count = number_of_non_missing - number_of_zeros
    valid = valid & (non_zero_count >= MIN_NON_ZERO_VALUES_FOR_PEARSON)

    with np.errstate(divide="ignore", invalid="ignore"):
        probabilities_of_zero = np.where(number_of_zeros > 0, number_of_zeros / number_of_non_missing, 0.0)

    failed_fitting_count = int(np.count_nonzero(~valid))
    return (
        np.where(valid, probabilities_of_zero, 0.0),
        np.where(valid, locs, 0.0),
        np.where(valid, scales, 0.0),
        np.where(valid, skews, 0.0),
        failed_fitting_count,
    )


def fit_columns(pooled: np.ndarray) -> dict[str, np.ndarray]:
    """Pearson Type III L-moment parameters of every column of ``pooled``, normal where the fit fails.

    This is SPAI's pooled fit of the continuous part, with no zero mass: every value is kept, zeros included. A
    column whose L-moments are invalid falls back to the normal distribution, the zero-skew Pearson Type III, and
    the fall back is logged as a ``distribution_fallback`` warning event.

    :param pooled: values shaped (samples, cells), NaN where missing
    :return: ``loc``, ``scale`` and ``skew``, one value per column
    """
    locs, scales, skews, fitted = lmoments.fit_spatial(pooled)
    if not fitted.all():
        fallback = normal.fit_columns(pooled)
        locs = np.where(fitted, locs, fallback["loc"])
        scales = np.where(fitted, scales, fallback["scale"])
        skews = np.where(fitted, skews, 0.0)
        _logger.bind(
            from_distribution="pearson",
            to_distribution="normal",
            reason="invalid L-moments",
            context="SPAI computation",
            failure_count=int(np.count_nonzero(~fitted)),
            total_count=int(fitted.size),
        ).warning("distribution_fallback")
    return {"loc": locs, "scale": scales, "skew": skews}


def fit_parameters(
    calibration_values: np.ndarray, time_steps_per_year: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Fit the probability of zero, loc, scale and skew of every calendar step of ``calibration_values``.

    The Rust fit, the cell-axis fit and the per-step loop give the same parameters; a step whose fit fails
    gets zeros for all four. :return: the four arrays, the count of failed fits, and the count of fits tried.
    """
    native_fit = _native_parameters(calibration_values)
    if native_fit is not None:
        probabilities_of_zero, locs, scales, skews, failed_fitting_count = native_fit
        total_fitting_count = math.prod(calibration_values.shape[1:])
    elif calibration_values.ndim > 2:
        probabilities_of_zero, locs, scales, skews, failed_fitting_count = fit_spatial(calibration_values)
        cell_count = int(np.prod(calibration_values.shape[2:], dtype=np.intp))
        total_fitting_count = time_steps_per_year * cell_count
    else:
        probabilities_of_zero = np.zeros((time_steps_per_year,))
        locs = np.zeros((time_steps_per_year,))
        scales = np.zeros((time_steps_per_year,))
        skews = np.zeros((time_steps_per_year,))

        failed_fitting_count = 0

        for time_step_index in range(time_steps_per_year):
            time_step_values = calibration_values[:, time_step_index]
            try:
                prob, loc, scale, skew = calculate_time_step_params(time_step_values)
                probabilities_of_zero[time_step_index] = prob
                locs[time_step_index] = loc
                scales[time_step_index] = scale
                skews[time_step_index] = skew
            except DistributionFittingError:
                # Handle fitting failures by using default values
                failed_fitting_count += 1
                probabilities_of_zero[time_step_index] = 0.0
                locs[time_step_index] = 0.0
                scales[time_step_index] = 0.0
                skews[time_step_index] = 0.0
        total_fitting_count = time_steps_per_year
    return probabilities_of_zero, locs, scales, skews, failed_fitting_count, total_fitting_count


def resolve(
    values: np.ndarray,
    params: dict[str, Any],
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
) -> tuple[_Parameters, np.ndarray | None]:
    """Fit or take the four Pearson Type III parameters as one set."""
    from climate_indices import compute

    supplied = [params.get(key) for key in ("prob_zero", "loc", "scale", "skew")]
    if all(parameter is None for parameter in supplied):
        probabilities_of_zero, locs, scales, skews = compute.pearson_parameters(
            values, data_start_year, calibration_start_year, calibration_end_year, periodicity
        )
    else:
        probabilities_of_zero, locs, scales, skews = cast(
            "tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]", tuple(supplied)
        )
    return {"prob_zero": probabilities_of_zero, "loc": locs, "scale": scales, "skew": skews}, None


def minimum_possible(
    skew: np.ndarray,
    loc: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """
    Compute the minimum possible value that can be fitted to a distribution
    described by a set of skew, loc, and scale parameters.

    :param skew:
    :param loc:
    :param scale:
    :return:
    """

    # A zero skew is the normal limit, whose support is the whole real line, and the
    # expressions below are 0/0 there. Give that case the infinite limit it implies,
    # so both support-limit masks stay disabled without floating-point warnings. The
    # limit follows the skew's sign (+inf below zero, -inf otherwise) because alpha also
    # overflows for a tiny negative skew, and the skew < 0 mask must then stay empty.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        alpha = 4.0 / (skew * skew)

        # calculate the lowest possible value that will
        # fit the distribution (i.e. Z = 0)
        result: np.ndarray = loc - ((alpha * scale * skew) / 2.0)
    return np.where(np.isinf(alpha), np.where(skew < 0, np.inf, -np.inf), result)


def _transform_cdf(values: np.ndarray, skew: np.ndarray, loc: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The Pearson Type III CDF of the transform, from the Rust kernel when it can take the inputs."""
    from climate_indices import compute

    cdf_values = _native_cdf(values, skew, loc, scale)
    if cdf_values is not None:
        return cdf_values
    try:
        result: np.ndarray = scipy.stats.pearson3.cdf(values, skew, loc, scale)
        return result
    except (ValueError, RuntimeError, FloatingPointError) as e:
        raise DistributionFittingError(
            f"Pearson Type III distribution CDF computation failed: {e}",
            distribution_name="pearson3",
            input_shape=values.shape,
            parameters={
                "skew": compute._summarize_array(skew, "skew"),
                "loc": compute._summarize_array(loc, "loc"),
                "scale": compute._summarize_array(scale, "scale"),
                "values": compute._summarize_array(values, "values"),
            },
            suggestion="Try using gamma distribution instead",
            underlying_error=e,
        ) from e


def transform(
    _fitted: Any,
    values: np.ndarray,
    parameters: _Parameters,
    _sample: np.ndarray | None,
    output_scale: OutputScale,
    zero_handling: ZeroHandling,
) -> np.ndarray:
    """
    Perform fitting of an array of values to a Pearson Type III distribution
    as described by the Pearson Type III parameters and probability of zero arguments.

    :param values: an array of values to fit to the Pearson Type III
        distribution described by the skew, loc, and scale
    :param parameters: ``prob_zero`` (the probability that the value is zero) and the ``skew``, ``loc`` and
        ``scale`` of the distribution, broadcast to ``values``
    :param output_scale: one of ``compute.OUTPUT_SCALES``; "probability" returns the
        fitted cumulative probability and "bounded" returns ``2p - 1``, both without
        the inverse-normal transform
    :param zero_handling: where a zero or trace value (below ``TRACE_LIMIT``, where the
        probability of zero is positive) is placed within the zero mass, which is
        the probability of zero plus the fitted mass below zero; a non-classic mode
        overrides the support-limit masks at those positions
    """
    from climate_indices import compute

    probabilities_of_zero = parameters["prob_zero"]
    skew = parameters["skew"]
    loc = parameters["loc"]
    scale = parameters["scale"]

    # only fit to the distribution if the values array is valid/not missing
    if np.all(np.isnan(values)):
        return values

    # This is a misnomer of sorts. For positively skewed Pearson Type III
    # distributions, there is a hard lower limit. For negatively skewed
    # distributions, the limit is on the upper end.
    minimums_possible = minimum_possible(skew, loc, scale)
    minimums_mask = (values <= minimums_possible) & (skew >= 0)
    maximums_mask = (values >= minimums_possible) & (skew < 0)

    # Not sure what the logic is here given that the inputs aren't
    # standardized values and Pearson III distributions could handle
    # these sorts of values just fine given the proper parameters.
    zero_mask = np.asarray((values < TRACE_LIMIT) & (probabilities_of_zero > 0.0))
    trace_mask = np.logical_and((values < TRACE_LIMIT), (probabilities_of_zero <= 0.0))

    # a zero position is scored at exactly zero, where the CDF is the fitted mass
    # below zero; the copy, made only where there is one to score, leaves the caller's
    # array alone. asanyarray keeps a masked array and unwraps a DataArray, which a
    # 2-D boolean mask cannot assign into
    has_zeros = np.any(zero_mask)
    if has_zeros:
        values = np.asanyarray(values).copy()
        values[zero_mask] = 0.0

    values = _transform_cdf(values=values, skew=skew, loc=loc, scale=scale)

    # Without a usable fit, F(0) is NaN and p0 alone remains. Reuse the same
    # CDF values for moved zeros before the support-limit masks can replace them.
    zero_masses = None
    if has_zeros:
        values[zero_mask] = np.nan_to_num(values[zero_mask])
        finite_fit = np.isfinite(skew) & np.isfinite(loc) & np.isfinite(scale)
        if not np.all(finite_fit):
            np.copyto(values, 0.0, where=zero_mask & ~finite_fit)
        if zero_handling != "classic":
            below_zero = np.max(values, axis=0, where=zero_mask, initial=0.0)
            # A float32 p0 can round the sum past 1.
            zero_masses = np.minimum(mix(probabilities_of_zero, below_zero), 1.0)

    # The normal-scale sentinels keep norm.ppf finite just inside the
    # distribution's support boundaries, where the CDF is exactly 0 or 1.
    # On the probability scales the computed CDF is the result, so the
    # boundaries are pinned to 0 and 1 instead of nudged inward (which would
    # report a probability the fitted distribution never assigns).
    if output_scale == "normal":
        values[trace_mask] = TRACE_LIMIT
        values[minimums_mask] = TRACE_LIMIT
        values[maximums_mask] = _UPPER_PIN
    else:
        values[minimums_mask] = 0.0
        values[maximums_mask] = 1.0

    if np.all(np.isnan(values)):
        return values

    # calculate the probability value, clipped between 0 and 1
    probabilities = np.clip(mix(probabilities_of_zero, values), 0.0, 1.0)
    fitted_values = to_output_scale(
        probabilities=probabilities,
        output_scale=output_scale,
        inverse_normal="native",
        native=compute._native,
        on_error=compute._ppf_failure(
            "Pearson",
            "pearson3",
            probabilities,
            {"skew": skew, "loc": loc, "scale": scale},
            "Try using gamma distribution instead",
        ),
    )

    # a non-classic mode moves the zero and trace positions, overriding the
    # support-limit masks there (ADR-0015, decision 2)
    if zero_masses is not None:
        fitted_values = place_zeros(
            fitted_values=fitted_values,
            zero_mask=zero_mask,
            probabilities_of_zero=zero_masses,
            zero_handling=zero_handling,
            output_scale=output_scale,
            movable=(probabilities_of_zero > 0.0) & (probabilities_of_zero < 1.0),
        )

    result: np.ndarray = fitted_values
    return result


def cdf(values: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    """Continuous Pearson Type III CDF, using the Rust kernel when the native gate allows.

    Diagnostics call this once per series with scalar parameters, which the kernel takes as one column.
    SciPy runs under the caller's NumPy error policy.
    """
    skew, loc, scale = parameters["skew"], parameters["loc"], parameters["scale"]
    # the kernel takes a block only under the all-ignore policy, so the default policy goes straight to SciPy
    # without building the arrays the kernel would need (diagnostics call this once per series). The reshape
    # below needs a plain array: a labelled series cannot take the new axis, and its labels would be dropped.
    if _native_backend.policy_allows() and _native_backend.plain_float64(values):
        column = values.ndim == 1
        native = _native_cdf(
            values[:, np.newaxis] if column else values, np.asanyarray(skew), np.asanyarray(loc), np.asanyarray(scale)
        )
        if native is not None:
            return native[:, 0] if column else native
    result: np.ndarray = scipy.stats.pearson3.cdf(values, skew, loc=loc, scale=scale)
    return result


def ppf(u: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    """Continuous Pearson Type III quantile function."""
    with np.errstate(all="ignore"):
        quantile: np.ndarray = scipy.stats.pearson3.ppf(
            u, parameters["skew"], loc=parameters["loc"], scale=parameters["scale"]
        )
    return quantile


def logpdf(values: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    """Continuous Pearson Type III log-density."""
    with np.errstate(all="ignore"):
        density: np.ndarray = scipy.stats.pearson3.logpdf(
            values, parameters["skew"], loc=parameters["loc"], scale=parameters["scale"]
        )
    return density


def _continuous_usable(parameters: Mapping[str, np.ndarray]) -> np.ndarray:
    locs, scales, skews = parameters["loc"], parameters["scale"], parameters["skew"]
    # an unfitted step is reported as all-zero parameters
    result: np.ndarray = ~((locs == 0) & (scales == 0) & (skews == 0))
    result &= np.isfinite(locs) & np.isfinite(scales) & (np.abs(skews) <= _MAX_ABS_SKEW) & (scales > 0)
    return result


#: Continuous Pearson Type III parameters usable and zero mass finite (matches ``Family.masses`` in ``_distributions``).
#: Diagnostics read it too, so a supplied fit with a non-finite ``prob_zero`` scores NaN there, as it does for gamma.
usable = with_finite_masses(_continuous_usable, ("prob_zero",))


def zero_mass(parameters: Mapping[str, np.ndarray], dtype: np.typing.DTypeLike = np.float64) -> np.ndarray:
    """The Pearson Type III zero mass ``m = p0 + (1 - p0) F(0)`` (ADR-0015, decision 10).

    ``F(0)`` is the fitted mass below zero, which joins the point mass. It is the probability the
    transform scores a zero at, from the same CDF, except that a classic zero at a support limit is pinned
    to the limit instead. ``m = p0`` where there is no usable fit to give an ``F(0)``. The sum is held at 1,
    which a float32 ``p0`` can round past. ``dtype`` is the values' dtype: the transform scores its zeros there, and
    float32 values are also what keeps its CDF off the native kernel.
    """
    p0 = np.asarray(parameters["prob_zero"])
    loc, scale, skew = parameters["loc"], parameters["scale"], parameters["skew"]
    # One row of columns is the layout the native kernel takes. The full (period, cell) parameters share the
    # array's rank, so the kernel would decline them, and F(0) would then come from SciPy while the transform's
    # F(0) comes from Rust, whose agreement is only contracted to 1e-10.
    columns = (1, p0.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        below_zero = np.nan_to_num(
            _transform_cdf(
                values=np.zeros(columns, dtype=dtype),
                skew=np.reshape(np.broadcast_to(np.asarray(skew), p0.shape), columns),
                loc=np.reshape(np.broadcast_to(np.asarray(loc), p0.shape), columns),
                scale=np.reshape(np.broadcast_to(np.asarray(scale), p0.shape), columns),
            )
        ).reshape(p0.shape)
    below_zero = np.where(np.isfinite(skew) & np.isfinite(loc) & np.isfinite(scale), below_zero, 0.0)
    result: np.ndarray = np.minimum(mix(p0, below_zero), 1.0)
    return result


def lost_valid_fraction(
    values: np.ndarray, parameters: dict[str, np.ndarray], standardized: np.ndarray | None = None
) -> float:
    """Fraction of valid input values lost by an actual or predicted Pearson transform.

    If transformed values are supplied, count their newly missing values directly.
    Otherwise, predict the loss from the fitted CDF and the transform's masks.
    The transform turns a value below ``TRACE_LIMIT`` into a finite sentinel wherever the zero
    mass is defined (:func:`transform`'s zero and trace masks), so only a NaN fitted CDF
    at or above that threshold is lost. A NaN zero mass loses every value. This mirrors
    the transform's NaN pattern, so the fall back is decided from the fit outcome
    without producing standardized values.
    """
    from climate_indices import compute

    valid = ~np.isnan(values)
    if not valid.any():
        return 0.0
    if standardized is not None:
        return float(np.count_nonzero(np.isnan(standardized[valid]))) / float(np.count_nonzero(valid))
    parameters = compute._broadcast_parameters(values, parameters)
    probabilities_of_zero = np.broadcast_to(np.asarray(parameters["prob_zero"], dtype=float), values.shape)
    skews = np.asarray(parameters["skew"], dtype=float)
    locs = np.asarray(parameters["loc"], dtype=float)
    scales = np.asarray(parameters["scale"], dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        probabilities = scipy.stats.pearson3.cdf(values, skews, loc=locs, scale=scales)
        minimums_possible = minimum_possible(skews, locs, scales)
    # mirror transform's masks: a value at or below the lower support and a value at
    # or above the upper one are pinned to a finite sentinel just like a zero or trace
    # value, so none of them counts as lost even when the fitted CDF is NaN there
    placed = (
        ((values < TRACE_LIMIT) & np.isfinite(probabilities_of_zero))
        | ((values <= minimums_possible) & (skews >= 0))
        | ((values >= minimums_possible) & (skews < 0))
    )
    lost = (np.isnan(probabilities) & ~placed) | np.isnan(probabilities_of_zero)
    return float(np.count_nonzero(lost & valid)) / float(np.count_nonzero(valid))
