"""The empirical (rank-based) distribution family (#1832).

Owns the rank transform, its native Rust dispatch, the hourly pooled-window counts, and the entry's supplied-set
validation and resolution. There is nothing to fit: the fit is the Calibration Period sample itself, which
:func:`resolve` returns for the transform to rank against, and zeros and negatives are ordinary values with no
zero mass. The family has no ``cdf``, ``ppf`` or ``logpdf``, so it is no ``suitability`` candidate.
``compute.transform_fitted_empirical`` remains a thin public wrapper, and ``compute`` keeps
``MIN_CALIBRATION_VALUES_FOR_EMPIRICAL`` and the pool-window rules, which the index layer calls.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from climate_indices import _native_backend
from climate_indices._distributions._scale import to_output_scale
from climate_indices.vocabulary import Distribution, OutputScale, Periodicity, ZeroHandling

__all__ = ["rank", "resolve", "transform", "validate"]

_Parameters = dict[str, np.ndarray]


def validate(_values: np.ndarray, params: dict[str, Any]) -> None:
    """Reject any supplied fitting parameter: a rank has none to take.

    :param params: the caller's ``fitting_params`` mapping
    :raises InvalidArgumentError: if ``params`` is not empty
    """
    from climate_indices import compute

    compute._validate_empirical_fitting_params(Distribution.empirical, params)


def resolve(
    values: np.ndarray,
    _params: dict[str, Any],
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
) -> tuple[_Parameters, np.ndarray | None]:
    """Take the Calibration Period sample, which is the whole fit.

    :param values: the folded values
    :param data_start_year: the initial year of ``values``
    :param calibration_start_year: the initial year of the Calibration Period
    :param calibration_end_year: the final year of the Calibration Period
    :param periodicity: the periodicity of ``values``
    :return: ``({}, calibration_values)``; the sample is the second item
    """
    from climate_indices import compute

    calibration_values, _, _ = compute._calibration_block(
        values, data_start_year, calibration_start_year, calibration_end_year, periodicity
    )
    return {}, calibration_values


def transform(
    fitted: Any,
    values: np.ndarray,
    _parameters: _Parameters,
    sample: np.ndarray | None,
    output_scale: OutputScale,
    _zero_handling: ZeroHandling,
) -> np.ndarray:
    """Rank ``values`` against the fit's sample, at the fit's pool window and scale.

    :param fitted: the ``FittedDistribution``, which supplies ``pool_window_days`` and ``scale``
    :param sample: the Calibration Period sample ``resolve`` returned
    :raises ValueError: if the fit has no sample
    """
    if sample is None:
        raise ValueError("An empirical fit requires a Calibration Period sample")
    return rank(values, sample, output_scale, pool_window_days=fitted.pool_window_days, scale=fitted.scale)


def _native_rank(values: np.ndarray, calibration_values: np.ndarray, output_scale: OutputScale) -> np.ndarray | None:
    """Use native ranking for matching float64 columns; keep broadcasting in Python."""
    from climate_indices import compute

    if not compute._native_float64(values, calibration_values) or values.shape[1:] != calibration_values.shape[1:]:
        return None
    native = _native_backend.kernels(compute._native, "empirical_transform")
    if native is None:
        return None
    result: np.ndarray = native.empirical_transform(
        _native_backend.as_columns(calibration_values), _native_backend.as_columns(values), output_scale == "normal"
    ).reshape(values.shape)
    # the kernel has already applied the inverse normal on the normal scale
    return result if output_scale == "normal" else to_output_scale(result, output_scale, inverse_normal="ndtri")


def _unmasked(array: np.ndarray) -> np.ndarray:
    """Return ``array`` with each masked entry as NaN, promoting an integer dtype to hold it."""
    if not np.ma.isMaskedArray(array):
        return array
    if not np.ma.is_masked(array):
        # nothing is masked, so keep the data and its exact integer comparisons: a masked-array
        # container alone must not promote an int64 beyond the 2 ** 53 a float64 can separate
        return np.ma.getdata(array)
    # shortcut: an integer sample with a masked entry above 2 ** 53 loses exact comparison; NaN needs a float
    return np.ma.filled(array.astype(np.result_type(array.dtype, np.float64)), np.nan)


def rank(
    values: np.ndarray,
    calibration_values: np.ndarray,
    output_scale: OutputScale,
    pool_window_days: int = 0,
    scale: int = 1,
) -> np.ndarray:
    """Rank values against the resolved Calibration Period sample.

    Zero ``pool_window_days`` (the default) ranks each calendar step against itself,
    the shipped hourly contract. A positive value pools the same hour on that many
    neighbouring days into the sample, a smoothed seasonal-diurnal climatology. A
    ``scale`` above one marks the ``scale - 1`` steps that follow each held-out
    29 February hour as held out too, so a scaled window that spans the synthesized
    day cannot enter another step's sample.

    :param values: the values to rank
    :param calibration_values: the Calibration Period sample, one row per year
    :param output_scale: one of ``compute.OUTPUT_SCALES``
    :param pool_window_days: neighbouring days on each side that join a step's sample
    :param scale: the number of steps each value was accumulated over
    """
    from climate_indices import compute

    # a masked entry is missing, but NumPy still reads its data in the count at or below while the
    # valid count excludes it, so p could reach 1 and the normal scale +inf; fill both before ranking
    values = _unmasked(values)
    calibration_values = _unmasked(calibration_values)

    # shortcut: pooled ranking stays in Python, add a Rust kernel if pooled hourly grids become hot
    native = None if pool_window_days else _native_rank(values, calibration_values, output_scale)
    if native is not None:
        return native

    # count the calibration values at or below each value one calibration year at a
    # time, so memory stays at one input-sized array whatever the record length; a
    # missing calibration value compares False and is not counted
    if pool_window_days:
        counts, valid_counts = _pooled_counts(values, calibration_values, pool_window_days, scale)
    else:
        counts = np.zeros(values.shape)
        for calibration_year in calibration_values:
            counts += calibration_year <= values
        valid_counts = np.count_nonzero(~np.isnan(calibration_values), axis=0)

    # the plotting position replaces the counts in place and the inverse-normal
    # transform writes into the same array: hourly blocks make this the widest
    # allocation in the pipeline, and probing for output_scale="normal" via
    # scipy.stats.norm.ppf peaked at about seven times the input
    missing = np.isnan(values)
    missing |= valid_counts < compute.MIN_CALIBRATION_VALUES_FOR_EMPIRICAL
    counts += 1.0
    counts /= valid_counts + 2.0
    counts[missing] = np.nan

    return to_output_scale(counts, output_scale, inverse_normal="ndtri")


def _pooled_counts(
    values: np.ndarray, calibration_values: np.ndarray, pool_window_days: int, scale: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Count each value against the same hour on a window of neighbouring days.

    The hourly layout stores one day as a contiguous block of 24 steps, so a whole-day
    shift is 24 steps along the period axis and ``np.roll`` wraps the year boundary. All
    of 29 February is held out of every window, because a non-leap year's 24 hours there
    are synthesized rather than observed; a target on 29 February is still scored, from
    its neighbouring days. A ``scale`` above one extends the holdout by the ``scale - 1``
    steps that follow each held-out hour in the flattened series the scaling ran on, so a
    scaled value that spans the synthesized day is held out as well; the mark starts a
    lookback of years before the sample, because the sample's flat positions begin at its
    first year while every scaled value was accumulated from the record start. Memory
    stays at one sample-sized temporary per offset, and the ranking cost multiplies by
    ``2 * pool_window_days + 1``.

    :return: the counts at or below each value, and the valid pooled sample size at each
        calendar step
    """
    from climate_indices import compute

    hours_per_day = compute._HOURS_PER_DAY
    # Promote integers and float32 to a NaN-capable float, but keep a higher-precision
    # float as-is so distinct calibration values cannot collapse into ties.
    sample = calibration_values.astype(np.result_type(calibration_values.dtype, np.float64), copy=True)
    # A scaled value at flat position p accumulates the ``scale`` steps ending at p, so it
    # is contaminated when p lies at or after a 29 February hour and before that hour plus
    # ``scale``. Mark every such position across the flattened series the scaling ran on.
    hours_per_year = sample.shape[1]
    calendar_steps = sample.shape[0] * hours_per_year
    held_out = np.zeros(calendar_steps, dtype=bool)
    february_29_start = 59 * hours_per_day
    # the sample's flat positions start at its first year, but the scaled values were
    # accumulated from the record start, so a 29 February in the year before the sample
    # can still lie inside the accumulation window; start the mark far enough back
    lookback_years = (scale + hours_per_day - 2) // hours_per_year + 1
    for year in range(-lookback_years, sample.shape[0]):
        start = year * hours_per_year + february_29_start
        stop = start + hours_per_day + scale - 1
        if stop > 0:
            held_out[max(start, 0) : stop] = True
    # index sample itself: a C-order reshape of a Fortran-ordered sample is a copy
    sample[held_out.reshape(sample.shape[:2])] = np.nan
    counts = np.zeros(values.shape)
    valid_counts = np.zeros(values.shape[1:], dtype=np.int64)
    for offset in range(-pool_window_days, pool_window_days + 1):
        shifted = np.roll(sample, offset * hours_per_day, axis=1)
        for calibration_year in shifted:
            counts += calibration_year <= values
        valid_counts += np.count_nonzero(~np.isnan(shifted), axis=0)
    return counts, valid_counts
