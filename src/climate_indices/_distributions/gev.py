"""The generalized extreme value (GEV) distribution family (#1832).

Owns the L-moment fit and its native Rust dispatch and gates, the transform, the continuous CDF, PPF, log-density
and usability predicate. The shape is Hosking's ``k``, which is SciPy's ``genextreme`` ``c``. There is no zero mass,
so ``zero_handling`` is ignored, and no fall back to another family. The fit runs in Rust when the native gate allows
(#1864). The CDF does not: a Rust block CDF measured slower than the NumPy one below (8.5 to 8.6 ms against 5.0 ms
on a (40, 12, 1000) block), so it is NumPy throughout, as are the PPF and the log-density. The transform's inverse
normal runs in Rust when the native gate allows (#1833). The zero-inflated GEV mixture kernels in ``zero_inflated``,
which reuse the ``gev`` crate module's L-moment helpers, are dispatched from ``lmoments`` (#1866) and are pinned
against ``lmoments.cdfgev`` (#1755).
``compute.gev_parameters`` delegates the fit to :func:`fit_parameters` and keeps the logging, and
``compute.transform_fitted_gev`` remains a thin public wrapper.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import scipy.stats

from climate_indices import _native_backend, lmoments
from climate_indices._distributions._scale import to_output_scale
from climate_indices.vocabulary import OutputScale, Periodicity, ZeroHandling

__all__ = ["cdf", "fit_parameters", "logpdf", "ppf", "resolve", "transform", "usable"]

_Parameters = dict[str, np.ndarray]

_as_columns = _native_backend.as_columns


def _native_parameters(
    calibration_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
    """The Rust GEV fit, shaped like the NumPy block it mirrors, or None.

    :return: loc, scale, and shape shaped (time_steps, ``*cells``), and the count of
        (time step, cell) fits that failed; None where the Python fit runs
    """
    from climate_indices import compute

    if not compute._native_lmoment_input(calibration_values):
        return None
    native = _native_backend.kernels(compute._native, "gev_parameters")
    if native is None:
        return None
    locs, scales, shapes, valid = native.gev_parameters(_as_columns(calibration_values))
    step_shape = calibration_values.shape[1:]
    return (
        locs.reshape(step_shape),
        scales.reshape(step_shape),
        shapes.reshape(step_shape),
        int(np.count_nonzero(~valid)),
    )


def fit_parameters(
    calibration_values: np.ndarray, time_steps_per_year: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Fit the loc, scale and shape of every calendar step of ``calibration_values``.

    The Rust fit, the cell-axis fit and the per-step loop give the same parameters; a step whose fit fails gets
    zeros for all three. The per-step loop also logs each failure from ``climate_indices.lmoments``; the Rust fit
    does not, and ``compute.gev_parameters`` reports the failure count either way. ``time_steps_per_year`` must be
    ``calibration_values.shape[1]``, which the only caller guarantees.
    :return: the three arrays, the count of failed fits, and the count of fits tried.
    """
    native_fit = _native_parameters(calibration_values)
    if native_fit is not None:
        locs, scales, shapes, failed_fitting_count = native_fit
        return locs, scales, shapes, failed_fitting_count, math.prod(calibration_values.shape[1:])

    if calibration_values.ndim > 2:
        locs, scales, shapes, valid = lmoments.fit_gev_spatial(calibration_values)
        failed_fitting_count = int(np.count_nonzero(~valid))
        total_fitting_count = time_steps_per_year * int(np.prod(calibration_values.shape[2:], dtype=np.intp))
        return locs, scales, shapes, failed_fitting_count, total_fitting_count

    locs = np.zeros((time_steps_per_year,))
    scales = np.zeros((time_steps_per_year,))
    shapes = np.zeros((time_steps_per_year,))
    failed_fitting_count = 0
    for time_step_index in range(time_steps_per_year):
        try:
            params = lmoments.fit_gev(calibration_values[:, time_step_index])
            locs[time_step_index] = params["loc"]
            scales[time_step_index] = params["scale"]
            shapes[time_step_index] = params["shape"]
        except ValueError:
            # a step that cannot be fitted is marked invalid by its zeroed scale
            failed_fitting_count += 1
    return locs, scales, shapes, failed_fitting_count, time_steps_per_year


def resolve(
    values: np.ndarray,
    params: dict[str, Any],
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
) -> tuple[_Parameters, np.ndarray | None]:
    """Fit or take the three GEV parameters as one set."""
    from climate_indices import compute

    # a mask is a missing marker, as the transform treats it
    if np.ma.isMaskedArray(values):
        values = np.ma.filled(values.astype(float), np.nan)
    supplied = (params.get("loc"), params.get("scale"), params.get("shape"))
    if all(parameter is None for parameter in supplied):
        locs, scales, shapes = compute.gev_parameters(
            values, data_start_year, calibration_start_year, calibration_end_year, periodicity
        )
    else:
        locs, scales, shapes = cast("tuple[np.ndarray, np.ndarray, np.ndarray]", supplied)
    return {"loc": locs, "scale": scales, "shape": shapes}, None


def usable(parameters: Mapping[str, np.ndarray]) -> np.ndarray:
    """Where the parameters are finite and the scale positive; an unfitted step is reported with a zero scale."""
    locs, scales, shapes = parameters["loc"], parameters["scale"], parameters["shape"]
    result: np.ndarray = np.isfinite(locs) & np.isfinite(scales) & np.isfinite(shapes) & (scales > 0.0)
    return result


def cdf(values: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    """Continuous GEV CDF.

    With parameters (loc, scale, shape ``k``) and ``z = (x − loc) / scale``,

        ``F(x) = exp(−(1 − k·z)^(1/k))``,

    evaluated as ``exp(−exp(−y))`` with ``y = −log1p(−k·z) / k`` so it stays accurate as ``k`` approaches zero, where
    ``y = z`` (the Gumbel limit, taken at ``k = 0`` exactly). The distribution has one finite end: above
    ``loc + scale/k`` for ``k > 0`` and below it for ``k < 0``. A finite value beyond that end maps to a probability of
    1 (``k > 0``) or 0 (``k < 0``). A NaN parameter gives NaN. A parameter that is infinite or a scale that is not
    positive can give a number that is not a probability of anything: :func:`usable` excludes those fits, and the
    transform and ``suitability`` both mask with it.
    """
    locs, scales, shapes = parameters["loc"], parameters["scale"], parameters["shape"]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        z = (values - locs) / scales
        shape_z = shapes * z
        gumbel = shapes == 0.0  # NOSONAR (S1244) exact zero is the Gumbel limit, not a tolerance
        y = np.where(gumbel, z, -np.log1p(-shape_z) / shapes)
        probabilities = np.exp(-np.exp(-y))
    beyond_finite_end = shape_z >= 1.0
    result: np.ndarray = np.where(beyond_finite_end, np.where(shapes > 0.0, 1.0, 0.0), probabilities)
    return result


def transform(
    _fitted: Any,
    values: np.ndarray,
    parameters: _Parameters,
    _sample: np.ndarray | None,
    output_scale: OutputScale,
    _zero_handling: ZeroHandling,
) -> np.ndarray:
    """Transform values through the fitted GEV cumulative distribution.

    A position whose parameters are missing, non-finite, or non-positive in scale is reported as NaN. A finite
    value beyond the fitted end maps to a probability of 0 or 1 (see :func:`cdf`), whose normal-scale z is infinite
    and which the index layer clips to its range.

    :param values: an array of values to transform
    :param parameters: ``loc``, ``scale`` and ``shape``, broadcastable to ``values``
    :param output_scale: one of ``compute.OUTPUT_SCALES``
    :return: transformed values, shaped like the broadcast of the parameters
    """
    if np.all(np.isnan(values)):
        return values

    from climate_indices import compute

    valid = usable(parameters)
    scaled = to_output_scale(
        probabilities=cdf(values=values, parameters=parameters),
        output_scale=output_scale,
        inverse_normal="native",
        native=compute._native,
    )
    result: np.ndarray = np.where(valid, scaled, np.nan)
    return result


def ppf(u: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    """Continuous GEV quantile function, from SciPy's ``genextreme`` (Hosking's ``k`` is its ``c``)."""
    with np.errstate(all="ignore"):
        quantile: np.ndarray = scipy.stats.genextreme.ppf(
            u, parameters["shape"], loc=parameters["loc"], scale=parameters["scale"]
        )
    return quantile


def logpdf(values: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    """Continuous GEV log-density from SciPy's ``genextreme``; ``-inf`` outside the fitted support."""
    with np.errstate(all="ignore"):
        density: np.ndarray = scipy.stats.genextreme.logpdf(
            values, parameters["shape"], loc=parameters["loc"], scale=parameters["scale"]
        )
    return density
