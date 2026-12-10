"""The generalized extreme value (GEV) distribution family (#1832).

Owns the L-moment fit, the transform, the continuous CDF, PPF, log-density and usability predicate. The shape is
Hosking's ``k``, which is SciPy's ``genextreme`` ``c``. There is no zero mass, so ``zero_handling`` is ignored, no
fall back to another family, and no native dispatch: every path is NumPy. The Rust GEV kernel in ``zero_inflated``
has no dispatcher and is pinned against ``lmoments.cdfgev`` (#1755). ``compute.gev_parameters`` delegates the fit to
:func:`fit_parameters` and keeps the logging, and ``compute.transform_fitted_gev`` remains a thin public wrapper.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import scipy.stats

from climate_indices import lmoments
from climate_indices._distributions._scale import to_output_scale
from climate_indices.vocabulary import OutputScale, Periodicity, ZeroHandling

__all__ = ["cdf", "fit_parameters", "logpdf", "ppf", "resolve", "transform", "usable"]

_Parameters = dict[str, np.ndarray]


def fit_parameters(
    calibration_values: np.ndarray, time_steps_per_year: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Fit the loc, scale and shape of every calendar step of ``calibration_values``.

    The cell-axis fit and the per-step loop give the same parameters; a step whose fit fails gets zeros for all
    three. :return: the three arrays, the count of failed fits, and the count of fits tried.
    """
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

    valid = usable(parameters)
    scaled = to_output_scale(cdf(values, parameters), output_scale, inverse_normal="scipy")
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
