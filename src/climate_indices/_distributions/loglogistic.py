"""The log-logistic (generalized logistic, GLO) distribution family (#1832).

Owns the L-moment fit and its native Rust dispatch and gates, the transform, the continuous CDF, PPF, log-density
and usability predicate, and the one shape tolerance. There is no zero mass, so ``zero_handling`` is ignored, and no
fall back to another family. ``compute.loglogistic_parameters`` delegates the fit to :func:`fit_parameters`, and
``compute.transform_fitted_loglogistic`` remains a thin public wrapper. Parameter resolution is :func:`resolve`,
which calls ``compute.loglogistic_parameters`` when no parameters are supplied.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import scipy.special

from climate_indices import _native_backend, lmoments
from climate_indices._distributions._scale import to_output_scale
from climate_indices.vocabulary import OutputScale, Periodicity, ZeroHandling

__all__ = [
    "SHAPE_TOLERANCE",
    "cdf",
    "fit_parameters",
    "fit_spatial",
    "logpdf",
    "ppf",
    "resolve",
    "transform",
    "usable",
]

_Parameters = dict[str, np.ndarray]

#: |shape| at or below this is treated as a zero-shape (ordinary logistic) GLO fit, matching PELGLO's SMALL
#: constant in the R lmom package.
SHAPE_TOLERANCE = 1e-6

_as_columns = _native_backend.as_columns
_per_column = _native_backend.per_column


def _native_parameters(
    calibration_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
    """The Rust GLO fit, shaped like the NumPy block it mirrors, or None.

    :return: loc, scale, and shape shaped (time_steps, ``*cells``), and the count of
        (time step, cell) fits that failed; None where the Python fit runs
    """
    from climate_indices import compute

    if not compute._native_lmoment_input(calibration_values):
        return None
    native = _native_backend.kernels(compute._native, "loglogistic_parameters")
    if native is None:
        return None
    locs, scales, shapes, valid = native.loglogistic_parameters(_as_columns(calibration_values))
    step_shape = calibration_values.shape[1:]
    return (
        locs.reshape(step_shape),
        scales.reshape(step_shape),
        shapes.reshape(step_shape),
        int(np.count_nonzero(~valid)),
    )


def _native_cdf(values: np.ndarray, locs: np.ndarray, scales: np.ndarray, shapes: np.ndarray) -> np.ndarray | None:
    """The Rust GLO CDF clipped to [0, 1], or None where the Python implementation runs."""
    from climate_indices import compute

    if values.ndim < 2 or not compute._native_float64(values):
        return None
    loc_columns = _per_column(locs, values)
    scale_columns = _per_column(scales, values)
    shape_columns = _per_column(shapes, values)
    if loc_columns is None or scale_columns is None or shape_columns is None:
        return None
    native = _native_backend.kernels(compute._native, "loglogistic_cdf")
    if native is None:
        return None
    probabilities: np.ndarray = native.loglogistic_cdf(_as_columns(values), loc_columns, scale_columns, shape_columns)
    return probabilities.reshape(values.shape)


def fit_spatial(calibration_values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Fit every (time step, cell) of a (years, time_steps, ``*cells``) block at once.

    :param calibration_values: calibration data with shape (years, time_steps, ``*cells``)
    :return: three parameter arrays shaped (time_steps, ``*cells``) and the count of
        failed (time step, cell) fits
    """
    locs, scales, shapes, valid = lmoments.fit_glo_spatial(calibration_values)
    failed_fitting_count = int(np.count_nonzero(~valid))
    return locs, scales, shapes, failed_fitting_count


def fit_parameters(
    calibration_values: np.ndarray, time_steps_per_year: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Fit the loc, scale and shape of every calendar step of ``calibration_values``.

    The Rust fit, the cell-axis fit and the per-step loop give the same parameters; a step whose fit fails
    gets zeros for all three. :return: the three arrays, the count of failed fits, and the count of fits tried.
    """
    native_fit = _native_parameters(calibration_values)
    if native_fit is not None:
        locs, scales, shapes, failed_fitting_count = native_fit
        total_fitting_count = math.prod(calibration_values.shape[1:])
    elif calibration_values.ndim > 2:
        locs, scales, shapes, failed_fitting_count = fit_spatial(calibration_values)
        cell_count = int(np.prod(calibration_values.shape[2:], dtype=np.intp))
        total_fitting_count = time_steps_per_year * cell_count
    else:
        locs = np.zeros((time_steps_per_year,))
        scales = np.zeros((time_steps_per_year,))
        shapes = np.zeros((time_steps_per_year,))
        failed_fitting_count = 0

        for time_step_index in range(time_steps_per_year):
            try:
                params = lmoments.fit_glo(calibration_values[:, time_step_index])
                locs[time_step_index] = params["loc"]
                scales[time_step_index] = params["scale"]
                shapes[time_step_index] = params["shape"]
            except ValueError:
                # a step that cannot be fitted is marked invalid by its zeroed scale,
                # and the transform reports NaN there rather than aborting the series
                failed_fitting_count += 1
        total_fitting_count = time_steps_per_year
    return locs, scales, shapes, failed_fitting_count, total_fitting_count


def resolve(
    values: np.ndarray,
    params: dict[str, Any],
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
) -> tuple[_Parameters, np.ndarray | None]:
    """Fit or take the three log-logistic parameters as one set."""
    from climate_indices import compute

    # a mask is a missing marker, as the transform treats it
    if np.ma.isMaskedArray(values):
        values = np.ma.filled(values.astype(float), np.nan)
    supplied = (params.get("loc"), params.get("scale"), params.get("shape"))
    if all(parameter is None for parameter in supplied):
        locs, scales, shapes = compute.loglogistic_parameters(
            values, data_start_year, calibration_start_year, calibration_end_year, periodicity
        )
    else:
        locs, scales, shapes = cast("tuple[np.ndarray, np.ndarray, np.ndarray]", supplied)
    return {"loc": locs, "scale": scales, "shape": shapes}, None


def _python_cdf(values: np.ndarray, locs: np.ndarray, scales: np.ndarray, shapes: np.ndarray) -> np.ndarray:
    """Hosking's ``cdfglo`` in NumPy: with ``z = (x - loc) / scale``, ``F = 1 / (1 + exp(-y))``.

    ``y = z`` for ``shape = 0``, else ``y = -log(1 - shape * z) / shape``. A finite value beyond the fitted support
    maps to 0 or 1. ``np.where`` evaluates both branches, so the zero-shape division is silenced rather than avoided.
    """
    negligible_shape = np.abs(shapes) <= SHAPE_TOLERANCE
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        z = (values - locs) / scales
        y = np.where(negligible_shape, z, -np.log(np.maximum(0.0, 1.0 - (shapes * z))) / shapes)
        probabilities = 1.0 / (1.0 + np.exp(-y))
    result: np.ndarray = np.clip(probabilities, 0.0, 1.0)
    return result


def usable(parameters: Mapping[str, np.ndarray]) -> np.ndarray:
    """Where the parameters are finite, with a positive scale and a shape inside the GLO's ``|shape| < 1`` support."""
    locs, scales, shapes = parameters["loc"], parameters["scale"], parameters["shape"]
    result: np.ndarray = (
        np.isfinite(locs) & np.isfinite(scales) & np.isfinite(shapes) & (scales > 0.0) & (np.abs(shapes) < 1.0)
    )
    return result


def transform(
    _fitted: Any,
    values: np.ndarray,
    parameters: _Parameters,
    _sample: np.ndarray | None,
    output_scale: OutputScale,
    _zero_handling: ZeroHandling,
) -> np.ndarray:
    """Transform values through the fitted GLO cumulative distribution.

    A position whose parameters are missing, non-finite, non-positive in scale, or
    outside the GLO's ``|shape| < 1`` support is reported as NaN. A finite value
    beyond the fitted support follows ``cdfglo`` (see :func:`_python_cdf`): it maps to a probability of 0 or 1,
    whose normal-scale z is infinite and which the index layer clips to its range.

    :param values: an array of values to transform
    :param parameters: ``loc``, ``scale`` and ``shape``, broadcastable to ``values``
    :param output_scale: one of ``compute.OUTPUT_SCALES``
    :return: transformed values, shaped like the broadcast of the parameters
    """
    if np.all(np.isnan(values)):
        return values

    locs, scales, shapes = parameters["loc"], parameters["scale"], parameters["shape"]
    valid = usable(parameters)
    probabilities = _native_cdf(values, locs, scales, shapes)
    if probabilities is None:
        probabilities = _python_cdf(values, locs, scales, shapes)

    from climate_indices import compute

    scaled = to_output_scale(
        probabilities=probabilities, output_scale=output_scale, inverse_normal="native", native=compute._native
    )
    result: np.ndarray = np.where(valid, scaled, np.nan)
    return result


def _native_plain_cdf(values: np.ndarray, operands: tuple[Any, Any, Any]) -> np.ndarray | None:
    """The kernel's CDF of a plain float64 ``values`` shaped like ``values``, or None where NumPy must run.

    Labelled or masked operands stay on the Python path, so their labels and masks are not dropped.
    """
    if not all(type(operand) is np.ndarray or np.isscalar(operand) for operand in operands):
        return None
    column = values.ndim == 1
    arrays = tuple(np.asarray(operand) for operand in operands)
    # a series is one column, so a parameter with a leading axis of its own would lose it, where NumPy broadcasts it
    if column and any(array.ndim >= 2 for array in arrays):
        return None
    native = _native_cdf(values[:, np.newaxis] if column else values, *arrays)
    if native is None:
        return None
    return native[:, 0] if column else native


def cdf(values: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    """Continuous GLO CDF, using the Rust kernel when the native gate allows.

    The kernel takes a block only under the all-ignore NumPy error policy, so the default policy goes straight to
    NumPy without building the arrays the kernel would need.
    """
    locs, scales, shapes = parameters["loc"], parameters["scale"], parameters["shape"]
    if _native_backend.policy_allows() and _native_backend.plain_float64(values):
        native = _native_plain_cdf(values, (locs, scales, shapes))
        if native is not None:
            return native
    return _python_cdf(values, locs, scales, shapes)


def ppf(u: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    """Continuous GLO quantile function: ``loc + scale * (1 - exp(-k y)) / k`` with ``y = logit(u)``."""
    with np.errstate(all="ignore"):
        logistic = np.abs(parameters["shape"]) <= SHAPE_TOLERANCE
        k = np.where(logistic, 0.0, parameters["shape"])
        y = scipy.special.logit(u)
        z = np.where(logistic, y, -np.expm1(-k * y) / np.where(logistic, 1.0, k))
        quantile: np.ndarray = parameters["loc"] + parameters["scale"] * z
    return quantile


def logpdf(values: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    """Hosking's generalized-logistic log-density, ``-inf`` outside the support.

    With ``z = (x - loc) / scale`` and ``y = -log(1 - k z) / k`` (``y = z`` as ``k -> 0``),
    ``log f = -log(scale) - (1 - k) y - 2 log(1 + exp(-y))``. The support is ``k z < 1``.
    """
    with np.errstate(all="ignore"):
        logistic = np.abs(parameters["shape"]) <= SHAPE_TOLERANCE
        k = np.where(logistic, 0.0, parameters["shape"])
        z = (values - parameters["loc"]) / parameters["scale"]
        argument = 1.0 - k * z
        inside = logistic | (argument > 0.0)
        y = np.where(logistic, z, -np.log(np.where(argument > 0.0, argument, 1.0)) / np.where(logistic, 1.0, k))
        log_density = -np.log(parameters["scale"]) - (1.0 - k) * y - 2.0 * np.logaddexp(0.0, -y)
        scored: np.ndarray = np.where(inside, log_density, -np.inf)
    return scored
