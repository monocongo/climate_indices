"""Flood Index standardized against annual maxima of effective precipitation."""

from __future__ import annotations

from datetime import date

import numpy as np
import numpy.typing as npt

from climate_indices.exceptions import InvalidArgumentError
from climate_indices.flood import _native as flood_native
from climate_indices.flood._common import _DAYS_PER_YEAR, _validated_pe


def _validate_year_start_month(year_start_month: object) -> int:
    if (
        isinstance(year_start_month, (bool, np.bool_))
        or not isinstance(year_start_month, (int, np.integer))
        or not 1 <= year_start_month <= 12
    ):
        raise InvalidArgumentError(
            "year_start_month must be an integer from 1 to 12.", argument_name="year_start_month"
        )
    return int(year_start_month)


def _validate_calibration_period(
    n_steps: int,
    data_start_year: object,
    calibration_year_initial: object,
    calibration_year_final: object,
    year_start_month: int,
) -> tuple[int, int, int, int]:
    if (
        isinstance(data_start_year, (bool, np.bool_))
        or not isinstance(data_start_year, (int, np.integer))
        or isinstance(calibration_year_initial, (bool, np.bool_))
        or not isinstance(calibration_year_initial, (int, np.integer))
        or isinstance(calibration_year_final, (bool, np.bool_))
        or not isinstance(calibration_year_final, (int, np.integer))
    ):
        raise InvalidArgumentError(
            "Calibration years must be integers.",
            argument_name="data_start_year/calibration_year_initial/calibration_year_final",
        )
    # a row index in a caller's narrow NumPy type overflows once multiplied by the year length
    start, initial, final = int(data_start_year), int(calibration_year_initial), int(calibration_year_final)
    offset = date(2000, year_start_month, 1).timetuple().tm_yday - 1
    last_year = start + (n_steps - offset) // _DAYS_PER_YEAR - 1
    if initial < start or final > last_year or final <= initial:
        raise InvalidArgumentError(
            "Calibration Period must span at least two complete annual periods.",
            argument_name="calibration_year_initial/calibration_year_final",
        )
    return start, initial, final, offset


def flood_index(
    pe: npt.ArrayLike,
    data_start_year: int,
    calibration_year_initial: int,
    calibration_year_final: int,
    *,
    year_start_month: int,
    spatial_time_major: bool = False,
) -> npt.NDArray[np.float64]:
    """Standardize daily PE against annual maxima in the Calibration Period.

    ``I_F = (PE - mean(PE_max)) / SD(PE_max)`` uses the population standard
    deviation (``ddof=0``). This describes flood potential, not flooding.
    The shared PE input uses the harmonic Byun and Wilhite Eq. (2) kernel,
    which is also Deo et al. (2015) Eq. (1).

    Args:
        pe: Effective precipitation in mm from :func:`effective_precipitation`.
            Input begins January 1 and has 366 positional days per year,
            including February 29 in every year. Convert Gregorian rainfall
            to the all-leap layout before computing PE. Accepts a 1-D series,
            ``(years, 366)``, or a Spatial Block ``(time, *cells)``. Missing
            observations may be NaN or masked.
        data_start_year: Calendar year of the first observation.
        calibration_year_initial: First start year of a complete annual period
            used for calibration.
        calibration_year_final: Last start year of a complete annual period
            used for calibration (inclusive).
        year_start_month: Calendar month beginning each annual period (1–12).
            Partial leading and trailing periods are excluded from calibration.
        spatial_time_major: Declare an ambiguous Spatial Block whose first
            cell axis has length 12 or 366. A 2-D array is ``(years, 366)``.

    Returns:
        Dimensionless daily index in the input shape. At least two finite
        annual maxima with nonzero variance are needed per cell; otherwise
        that cell's index is NaN. Missing PE remains NaN.

    Raises:
        InvalidArgumentError: If PE, year_start_month, or Calibration Period
            is invalid.
        InputTypeError: If PE is non-numeric.
        DataShapeError: If the input has no time axis or an invalid year layout.
        ValueError: If a Spatial Block has an undeclared ambiguous shape.
    """
    month = _validate_year_start_month(year_start_month)
    values = _validated_pe(pe, spatial_time_major)

    series = values.reshape(-1) if values.ndim == 2 else values
    data_start_year, calibration_year_initial, calibration_year_final, offset = _validate_calibration_period(
        series.shape[0], data_start_year, calibration_year_initial, calibration_year_final, month
    )
    native_result = flood_native.flood_index(
        series,
        (calibration_year_initial - data_start_year) * _DAYS_PER_YEAR + offset,
        calibration_year_final - calibration_year_initial + 1,
    )
    if native_result is not None:
        return native_result.reshape(values.shape)
    maxima = []
    for year in range(calibration_year_initial, calibration_year_final + 1):
        start = (year - data_start_year) * _DAYS_PER_YEAR + offset
        annual = series[start : start + _DAYS_PER_YEAR]
        maxima.append(np.max(np.where(np.isfinite(annual), annual, -np.inf), axis=0))
    sample = np.stack(maxima)
    valid = np.isfinite(sample)
    counts = valid.sum(axis=0)
    mean = np.divide(
        np.where(valid, sample, 0).sum(axis=0), counts, out=np.full(counts.shape, np.nan), where=counts > 0
    )
    deviations = np.where(valid, sample - mean, 0)
    variance = np.divide(
        (deviations * deviations).sum(axis=0), counts, out=np.full(counts.shape, np.nan), where=counts > 1
    )
    result = np.full(series.shape, np.nan)
    rounding = 8 * np.finfo(np.float64).eps * np.abs(mean)
    with np.errstate(invalid="ignore", divide="ignore"):
        np.divide(series - mean, np.sqrt(variance), out=result, where=variance > rounding * rounding)
    return result.reshape(values.shape)
