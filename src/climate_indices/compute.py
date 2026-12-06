"""
Common classes and functions used to compute the various climate indices.
"""

import contextlib
import contextvars
import functools
import math
import warnings
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import scipy.special
import scipy.stats
from structlog.stdlib import BoundLogger

from climate_indices import _native_backend, lmoments, utils
from climate_indices._calibration_period import MIN_CALIBRATION_YEARS as MIN_CALIBRATION_YEARS
from climate_indices._calibration_period import CalibrationPeriod, resolve_calibration_period
from climate_indices.exceptions import (
    CalibrationPeriodClampedWarning,
    DistributionFittingError,
    GoodnessOfFitWarning,
    InsufficientDataError,
    InvalidArgumentError,
    MissingDataWarning,
    PearsonFittingError,
    PeriodicityError,
    ShortCalibrationWarning,
)
from climate_indices.logging_config import get_logger
from climate_indices.vocabulary import (
    _PERIOD_LENGTHS,
    OUTPUT_SCALES,
    Aggregation,
    Distribution,
    OutputScale,
    Periodicity,
    ZeroHandling,
    _validate_hourly_distribution,
)
from climate_indices.vocabulary import _ZERO_HANDLING_MODES as _ZERO_HANDLING_MODES
from climate_indices.vocabulary import _validate_aggregation as _validate_aggregation
from climate_indices.vocabulary import _validate_zero_handling as _validate_zero_handling
from climate_indices.vocabulary import validate_output_scale as validate_output_scale

# this family's switch on the optional Rust kernels (climate_indices._native_backend);
# None runs every computation below on its pure-Python implementation
_native = _native_backend.EXTENSION

# Whether a fit may emit its calibration-quality and goodness-of-fit warnings. A parametric bootstrap
# refits simulated samples, whose warnings would describe no real series. A ContextVar is scoped to the
# calling thread or task, so unlike warnings.catch_warnings() it cannot hide a warning from, or leak a
# filter into, a concurrent spatial block.
_FIT_WARNINGS_ENABLED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "climate_indices_fit_warnings_enabled", default=True
)


@contextlib.contextmanager
def _fit_warnings_suppressed() -> Generator[None]:
    """Fit inside this block without the fit-quality warnings or the fit log events.

    The checks that raise the warnings are skipped as well, so a refit of simulated data also saves their cost.
    """
    token = _FIT_WARNINGS_ENABLED.set(False)
    try:
        yield
    finally:
        _FIT_WARNINGS_ENABLED.reset(token)


class _SilentLogger:
    """Takes the place of a bound logger for a fit of simulated data, whose events describe no real series."""

    def bind(self, **_fields: Any) -> "_SilentLogger":
        return self

    def __getattr__(self, _event_method: str) -> Callable[..., None]:
        return lambda *_args, **_kwargs: None


def _fit_logger(**fields: Any) -> Any:
    """The module logger bound to ``fields``, or a silent one inside :func:`_fit_warnings_suppressed`."""
    return (_logger if _FIT_WARNINGS_ENABLED.get() else _SilentLogger()).bind(**fields)


# declare the function names that should be included in the public API for this module
__all__ = [
    "FitDiagnostics",
    "Distribution",
    "Periodicity",
    "Aggregation",
    "OutputScale",
    "OUTPUT_SCALES",
    "validate_output_scale",
    "fit_and_standardize",
    "fit_diagnostics",
    "prepare_scaled",
    "is_all_missing",
    "prepare_input_shape",
    "reshape_time_major",
    "unfold_time_major",
    "sum_to_scale",
    "beta_parameters",
    "gev_parameters",
    "transform_fitted_beta",
    "transform_fitted_gamma",
    "transform_fitted_gev",
    "transform_fitted_loglogistic",
    "transform_fitted_pearson",
    "DistributionFittingError",
    "InsufficientDataError",
    "PearsonFittingError",
    "DistributionFallbackStrategy",
    "ZeroHandling",
]

# module-level structlog logger
_logger = get_logger(__name__)

# Configuration constants for distribution fitting and validation
# Minimum number of non-zero values required for Pearson Type III L-moments computation
MIN_NON_ZERO_VALUES_FOR_PEARSON = 4

# Maximum failure rate threshold before issuing high failure rate warnings
# Values above this percentage indicate systemic issues with the dataset
HIGH_FAILURE_RATE_THRESHOLD = 0.8  # 80%

# Data quality warning thresholds
# Maximum acceptable proportion of missing data in calibration period
MISSING_DATA_THRESHOLD = 0.20  # 20%

# Minimum number of valid Calibration Period values a calendar step needs before the
# empirical transform ranks against it, the n_thres default of the SEI oracle (#1160)
MIN_CALIBRATION_VALUES_FOR_EMPIRICAL = 10

#: One day of the hourly layout, the block a pooled window shifts by.
_HOURS_PER_DAY = 24

# Kolmogorov-Smirnov test p-value threshold for goodness-of-fit warnings
GOODNESS_OF_FIT_P_VALUE_THRESHOLD = 0.05

#: How far outside [0, 1] a value may sit before the beta path rejects it. The
#: tolerance absorbs the rounding of a windowed mean over bounded values, which can
#: land a few ulps outside the range, and no real out-of-support observation.
_BETA_SUPPORT_TOLERANCE = 1e-12


class DistributionFallbackStrategy:
    """Strategy class for managing Pearson→Gamma distribution fallback logic."""

    def __init__(self, max_nan_percentage: float = 0.5, high_failure_threshold: float = 0.8) -> None:
        """
        Initialize the fallback strategy.

        :param max_nan_percentage: Maximum percentage of NaN values before triggering fallback
        :param high_failure_threshold: Failure rate threshold for issuing warnings
        """
        self.max_nan_percentage = max_nan_percentage
        self.high_failure_threshold = high_failure_threshold
        self._logger = get_logger(self.__class__.__name__)

    def log_fallback_warning(self, reason: str, context: str = "") -> None:
        """Emit the ``distribution_fallback`` event recording the distribution swap."""
        if not _FIT_WARNINGS_ENABLED.get():
            return
        self._logger.bind(
            from_distribution="pearson",
            to_distribution="gamma",
            reason=reason,
            context=context,
        ).warning("distribution_fallback")

    def should_fallback_from_excessive_nans(self, values: np.ndarray) -> bool:
        """Check if fallback is needed due to excessive NaN values."""
        if values.size == 0:
            return True
        nan_percentage = np.count_nonzero(np.isnan(values)) / values.size
        return bool(nan_percentage > self.max_nan_percentage)

    def should_warn_high_failure_rate(self, failure_count: int, total_count: int) -> bool:
        """Check if high failure rate warning should be issued."""
        if total_count == 0:
            return False
        failure_rate = failure_count / total_count
        return bool(failure_rate > self.high_failure_threshold)

    def log_high_failure_rate(self, failure_count: int, total_count: int, context: str = "") -> None:
        """Log high failure rate warning."""
        if not _FIT_WARNINGS_ENABLED.get():
            return
        failure_rate = failure_count / total_count if total_count > 0 else 0
        message = (
            f"High failure rate for Pearson Type III distribution fitting: {failure_count}/{total_count} "
            f"time steps failed ({failure_rate:.1%} failure rate). This typically occurs with extensive zero "
            f"precipitation patterns that are better handled by Gamma distribution. "
            f"Results may contain many default parameter values."
        )
        if context:
            message += f" Context: {context}"
        self._logger.warning(message)


# Global fallback strategy instance
_default_fallback_strategy = DistributionFallbackStrategy()


def _map_non_normal_scale(probabilities: np.ndarray, output_scale: OutputScale) -> np.ndarray | None:
    """Map fitted cumulative probabilities to the requested scale.

    Returns None for the default "normal" scale, whose z-scores come from the
    inverse-normal transform, so the caller keeps its own error handling there.
    """
    if output_scale == "probability":
        return probabilities
    if output_scale == "bounded":
        return (2.0 * probabilities) - 1.0
    return None


def _require_periodicity(periodicity: Periodicity, operation: str, ndim: int | None = None) -> None:
    """Raise ``PeriodicityError`` unless ``periodicity`` is a ``Periodicity`` member.

    Shared by the paths that would otherwise accept any value without reading it:
    an input already shaped (years, periods, ...) and an all-missing input that
    returns early.
    """
    if isinstance(periodicity, Periodicity):
        return
    if periodicity is None:
        reason = "missing_periodicity"
        shape = "1-D input" if ndim == 1 else "Input"
        message = f"{shape} array requires a corresponding periodicity argument, none provided"
    else:
        reason = "unsupported_periodicity"
        message = f"Unsupported periodicity argument: '{periodicity}'"
    _logger.error("validation_error", operation=operation, reason=reason, periodicity=str(periodicity))
    raise PeriodicityError(message, periodicity_value=str(periodicity))


def _validate_array(
    values: np.ndarray,
    periodicity: Periodicity,
) -> np.ndarray:
    """
    Basic data cleaning and validation.

    :param values: array of values to be used as input
    :param periodicity: specifies whether data is monthly or daily
    :return: data array corresponding to the input array converted to
        the correct shape for the specified periodicity
    """

    # validate (and possibly reshape) the input array
    if len(values.shape) == 1:
        if periodicity is None:
            message = "1-D input array requires a corresponding periodicity argument, none provided"
            _logger.error(
                "validation_error",
                operation="validate_array",
                reason="missing_periodicity",
                shape=str(values.shape),
            )
            raise PeriodicityError(message, periodicity_value=str(periodicity))

        elif isinstance(periodicity, Periodicity):
            # we've been passed a 1-D array with shape (months), (days), or (hours),
            # reshape it to 2-D with shape (years, period_length)
            values = utils.reshape_to_2d(values, periodicity.period_length)

        else:
            message = f"Unsupported periodicity argument: '{periodicity}'"
            _logger.error(
                "validation_error",
                operation="validate_array",
                reason="unsupported_periodicity",
                periodicity=str(periodicity),
            )
            raise PeriodicityError(message, periodicity_value=str(periodicity))

    elif len(values.shape) < 2 or values.shape[1] not in _PERIOD_LENGTHS:
        # not a 1-D array, and no valid period axis: an already-reshaped spatial
        # array carries its periods along axis 1, i.e. (years, periods, *cells)
        message = f"Invalid input array with shape: {values.shape}"
        _logger.error(
            "validation_error",
            operation="validate_array",
            reason="invalid_shape",
            shape=str(values.shape),
        )
        raise ValueError(message)

    else:
        # an input already shaped (years, periods, ...) is not reshaped, but its
        # periodicity is still an argument of the computation and must be valid
        _require_periodicity(periodicity, "validate_array")

    return values


def sum_to_scale(
    values: np.ndarray,
    scale: int,
) -> np.ndarray:
    """
    Compute a sliding sums array using 1-D convolution. The initial
    (scale - 1) elements of the result array will be padded with np.nan values.
    Missing values are not ignored, i.e. if a np.nan
    (missing) value is part of the group of values to be summed then the sum
    will be np.nan. A masked value counts as missing: a masked array is returned as
    a plain array with NaN at the masked positions, at every scale including 1.

    A time-major spatial array with shape (time, ``*cells``) is summed window-wise along
    its time axis, so every cell's sliding sums are computed by one vectorized pass.

    For example if the first array is [3, 4, 6, 2, 1, 3, 5, 8, 5] and
    the number of values to sum is 3 then the resulting array
    will be [np.nan, np.nan, 13, 12, 9, 6, 9, 16, 18].

    More generally::

        Y = f(X, n)

        Y[i] = np.nan, where i < n - 1
        Y[i] = sum(X[i - n + 1 : i + 1]), where i >= n - 1 and X[i - n + 1 : i + 1] contains no NaN values
        Y[i] = np.nan, where i >= n - 1 and X[i - n + 1 : i + 1] contains one or more NaN values

    :param values: the array of values over which we'll compute sliding sums
    :param scale: the number of values for which each sliding summation will
        encompass, for example if this value is 3 then the first two elements of
        the output array will contain the pad value and the third element of the
        output array will contain the sum of the first three elements, and so on
    :return: an array of sliding sums, equal in length to the input values
        array, left padded with NaN values
    """

    if np.ma.isMaskedArray(values):
        # a masked value stands for a missing value: make it an explicit NaN so the
        # convolution below and the window-wise spatial sum see the missing marker
        # rather than the data under the mask (np.convolve reads under it)
        # cast to float so numeric strings stay numeric; a complex value keeps its imaginary part
        dtype = np.result_type(values.dtype, np.float64) if np.iscomplexobj(values) else float
        values = np.ma.filled(values.astype(dtype), np.nan)

    # don't bother if the number of values to sum is 1
    if scale == 1:
        return values

    native = _native_backend.kernels(_native, "trailing_sum")
    if (
        native is not None
        and type(scale) is int
        and values.ndim > 2
        and _native_backend.takes(values)
        and values.flags.c_contiguous
        and 1 < scale <= values.shape[0]
    ):
        # shortcut: a one-dimensional series keeps np.convolve, whose sequential (through 11) and
        # BLAS-capable dot orders differ from the kernel's pairwise grouping, and which is faster at
        # every measured length. Dispatch only a Spatial Block.
        block = values.reshape(values.shape[0], -1)
        sums: np.ndarray = native.trailing_sum(block, scale)
        return sums.reshape(values.shape)

    if values.ndim > 2:
        # time-major spatial arrays are summed window-wise along the time axis: one
        # vectorized window per time step for every cell, no per-cell Python loop
        # (np.convolve is 1-D only). The NaN pad is float64, as the 1-D path's
        # np.hstack([np.nan, ...]) is, so single-precision input still accumulates in
        # double precision.
        pad_shape = (scale - 1, *values.shape[1:])
        padded = np.concatenate((np.full(pad_shape, np.nan, dtype=float), values))
        window_sums: np.ndarray = np.lib.stride_tricks.sliding_window_view(padded, scale, axis=0).sum(axis=-1)
        return window_sums

    # np.convolve swaps its arguments when no complete window fits. Keep its dtype
    # promotion and leave validation of other inputs to the usual convolution path.
    if (
        values.ndim == 1
        and isinstance(scale, (int, np.integer))
        and 0 < values.size < scale
        and values.dtype.kind in "buifcO"
    ):
        if values.dtype.kind == "O":
            # np.convolve raises TypeError on non-numeric elements, so keep that contract
            np.multiply(values, 1.0)
        return np.full(values.shape, np.nan, dtype=np.result_type(values.dtype, np.float64))

    # get the valid sliding summations with 1D convolution
    sliding_sums = np.convolve(values, np.ones(scale), mode="valid")

    # pad the first (n - 1) elements of the array with NaN values
    return np.hstack(([np.nan] * (scale - 1), sliding_sums))

    # BELOW FOR dask/xarray DataArray integration
    # # pad the values array with (scale - 1) NaNs
    # values = pad(values, pad_width=(scale - 1, 0), mode='constant', constant_values=np.nan)
    #
    # start = 1
    # end = -(scale - 2)
    # return convolve(values, np.ones(scale), mode='reflect', cval=0.0, origin=0)[start: end]


def _log_and_raise_shape_error(shape: tuple[int, ...]) -> None:
    message = f"Invalid shape of input data array: {shape}"
    _logger.error(
        "validation_error",
        operation="validate_shape",
        reason="invalid_shape",
        shape=str(shape),
    )
    raise ValueError(message)


def is_all_missing(values: np.ndarray) -> bool:
    """Whether every value in an array is missing, i.e. masked or NaN.

    This is the single owner of all-missing detection for the fitting-based
    indices, used by ``prepare_scaled`` and the shared standardized-index
    pipeline so the two cannot drift.
    """
    return bool((isinstance(values, np.ma.MaskedArray) and values.mask.all()) or np.all(np.isnan(values)))


# +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def reshape_time_major(values: np.ndarray, periodicity: Periodicity) -> np.ndarray:
    """
    Reshape a time-major spatial array to (years, periods, ``*cells``).

    The spatial counterpart of ``utils.reshape_to_2d``: the time axis is folded onto
    a new period axis while every trailing cell dimension is left untouched, and a
    trailing partial period is padded with NaN values as in the 1-D case.

    :param values: time-major array of values, shape (time, ``*cells``)
    :param periodicity: specifies whether data is monthly (12), daily (366), or hourly (8784)
    :return: the values with shape (years, period_length, ``*cells``)
    :raises PeriodicityError: if periodicity is not a ``Periodicity`` member
    """
    if not isinstance(periodicity, Periodicity):
        raise PeriodicityError(f"Invalid periodicity argument: {periodicity}", periodicity_value=str(periodicity))

    period_length = periodicity.period_length
    cell_shape = values.shape[1:]
    final_period_values = values.shape[0] % period_length
    if final_period_values > 0:
        pads = [(0, period_length - final_period_values)] + [(0, 0)] * len(cell_shape)
        values = np.pad(values, pads, mode="constant", constant_values=np.nan)

    result: np.ndarray = values.reshape(-1, period_length, *cell_shape)
    _logger.debug(
        "array_reshaped",
        operation="reshape_time_major",
        input_shape=str(cell_shape),
        output_shape=str(result.shape),
    )
    return result


def unfold_time_major(values: np.ndarray, original_shape: tuple[int, ...]) -> np.ndarray:
    """
    Restore the caller's input layout after fitting a time-major block.

    The inverse of :func:`reshape_time_major` for a fitted array: a 3-or-more-
    dimensional input folds back to (time, ``*cells``) and is trimmed to its original
    time length, dropping any padded calendar step; a 1-D or 2-D input was one series,
    so the fitted (years, periods) array is flattened to a single dimension. This is
    the single owner of the unfold step shared by the standardized-index pipeline.

    :param values: the fitted array, shape (years, periods, ``*cells``) for a
        time-major block or (years, periods) for a series
    :param original_shape: the shape of the input the caller handed in
    :return: the fitted values in the caller's layout
    """
    if len(original_shape) > 2:
        return values.reshape(-1, *values.shape[2:])[: original_shape[0]]
    return values.flatten()[: int(np.prod(original_shape))]


def reshape_values(values: np.ndarray, periodicity: Periodicity) -> np.ndarray:
    if isinstance(periodicity, Periodicity):
        return utils.reshape_to_2d(values, periodicity.period_length)
    else:
        raise PeriodicityError(f"Invalid periodicity argument: {periodicity}", periodicity_value=str(periodicity))


def validate_values_shape(values: np.ndarray) -> int:
    if len(values.shape) != 2 or values.shape[1] not in _PERIOD_LENGTHS:
        _log_and_raise_shape_error(shape=values.shape)
    return int(values.shape[1])


def _summarize_array(arr: np.ndarray | None, name: str = "array") -> str:
    """Summarize a numpy array for error messages.

    For small arrays (≤12 elements), returns the full array representation.
    For larger arrays, returns a summary with shape, min, max, mean, and nan count.

    Args:
        arr: The array to summarize, or None
        name: Name to use in the summary (e.g., "alphas", "values")

    Returns:
        A string representation suitable for error messages
    """
    if arr is None:
        return f"{name}=None"

    if arr.size <= 12:
        return f"{name}={arr}"

    nan_count = np.sum(np.isnan(arr))
    # use nanmin/nanmax/nanmean to avoid errors when all values are NaN
    min_val = np.nanmin(arr) if not np.all(np.isnan(arr)) else np.nan
    max_val = np.nanmax(arr) if not np.all(np.isnan(arr)) else np.nan
    mean_val = np.nanmean(arr) if not np.all(np.isnan(arr)) else np.nan

    return (
        f"{name}: shape={arr.shape}, "
        f"min={min_val:.4g}, max={max_val:.4g}, mean={mean_val:.4g}, "
        f"nan_count={nan_count}/{arr.size}"
    )


def _calibration_probability_of(calibration_values: np.ndarray, boundary: float) -> np.ndarray:
    """
    The fraction of each calendar step's non-missing calibration values at ``boundary``.

    A step (or cell) with no non-missing calibration value has no defined mass at the
    boundary, which is reported as NaN.

    :param calibration_values: calibration data, shape (years, time_steps) or
        (years, time_steps, ``*cells``)
    :param boundary: the value whose mass is counted, 0.0 or 1.0 for the beta
        distribution's two boundary point masses
    :return: probabilities at the boundary, shape (time_steps,) or (time_steps, ``*cells``)
    """
    if np.ma.isMaskedArray(calibration_values):
        # a mask is a missing marker, so it must not count as a non-missing value
        calibration_values = np.ma.filled(calibration_values.astype(float), np.nan)
    number_at_boundary = np.count_nonzero(calibration_values == boundary, axis=0)
    number_of_non_missing = np.count_nonzero(~np.isnan(calibration_values), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        probabilities: np.ndarray = np.where(
            number_of_non_missing > 0, number_at_boundary / number_of_non_missing, np.nan
        )
    return probabilities


def _calibration_probabilities_of_zero(calibration_values: np.ndarray) -> np.ndarray:
    """The zero fraction of each calendar step's non-missing calibration values (ADR-0015)."""
    return _calibration_probability_of(calibration_values, 0.0)


def _validate_probability_mass(values: np.ndarray, probabilities: np.ndarray, name: str) -> np.ndarray:
    """
    Reject a supplied boundary point mass that does not fit the values.

    Its cell dimensions follow the rule for Pearson Type III parameters, and every
    value must lie in [0, 1]; NaN marks a step whose mass is undefined, as a step
    without calibration data reports it.

    :param values: the validated values, shape (years, time_steps) or
        (years, time_steps, ``*cells``)
    :param probabilities: the supplied mass
    :param name: the ``fitting_params`` key the mass was supplied under
    :return: the mass as a float array
    :raises ValueError: if the shape or a value does not fit
    """
    probabilities = np.asarray(probabilities, dtype=float)
    period_length = values.shape[1]
    if probabilities.ndim == 1 and probabilities.shape[0] != period_length:
        raise ValueError(
            f"Fitting parameter '{name}' has shape {probabilities.shape}, which must carry "
            f"the period length {period_length}"
        )
    _validate_pearson_parameter_cells(values, ((name, probabilities),))
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError(f"Fitting parameter '{name}' must lie in [0, 1], or be NaN where a step's mass is undefined")
    return probabilities


def _validate_broadcastable_parameters(
    target_shape: tuple[int, ...], named_parameters: tuple[tuple[str, np.ndarray | None], ...]
) -> None:
    """
    Reject a supplied gamma ``alpha`` or ``beta`` that does not broadcast to ``target_shape``.

    Any shape NumPy broadcasts without growing the target, such as ``(periods, 1, 1)``
    for a ``(years, periods, lat, lon)`` block, stays accepted; one that would fail or
    add axes raises ``ValueError`` naming the parameter rather than an error from NumPy.

    :param target_shape: the shape the parameter is applied to
    :param named_parameters: (name, parameter) pairs, where a parameter may be None
    :raises ValueError: if a parameter does not broadcast to ``target_shape``
    """
    for name, parameter in named_parameters:
        if parameter is None:
            continue
        shape = np.shape(parameter)
        if len(shape) == 1 and len(target_shape) > 2:
            shape = (1, shape[0], *([1] * (len(target_shape) - 2)))
        try:
            broadcasts = np.broadcast_shapes(target_shape, shape) == tuple(target_shape)
        except ValueError:
            broadcasts = False
        if not broadcasts:
            raise ValueError(
                f"Fitting parameter '{name}' has shape {shape}, which does not broadcast to the "
                f"values' shape {tuple(target_shape)}; give one value per period, or per period and cell"
            )


def _place_zeros(
    fitted_values: np.ndarray,
    zero_mask: np.ndarray,
    probabilities_of_zero: np.ndarray,
    zero_handling: ZeroHandling,
    output_scale: OutputScale = "normal",
    *,
    upper: bool = False,
    movable: np.ndarray | None = None,
) -> np.ndarray:
    """
    Give the zero positions the score a zero-handling mode assigns.

    ``"classic"`` returns ``fitted_values`` unchanged. The other modes overwrite the
    positions in ``zero_mask`` with a score computed in closed form from each step's
    effective probability of zero ``p0``, the one the transform used after its
    invalid-fit resets (for Pearson Type III, the zero mass of ADR-0015,
    decision 10): on the normal scale ``Φ⁻¹(p0 / 2)`` for
    ``"center_of_mass"`` and ``−φ(Φ⁻¹(p0)) / p0`` for ``"mean_zero"``. On the
    probability and bounded scales both modes place a zero at ``p0 / 2``, the centre
    of the zero mass, mapped to the requested scale; the ``"mean_zero"`` property
    is defined on the normal scale only (ADR-0015, decision 7). Only steps with
    ``0 < p0 < 1`` are moved; at ``p0 == 0`` or ``p0 == 1`` every mode keeps the
    classic result (ADR-0015, decision 5).

    ``upper=True`` places the beta distribution's mass at 1 instead of the mass at 0:
    it mirrors every position about 1/2, because the mass sits at the top of the
    support, so its centre of mass is ``1 − p1 / 2`` and the normal-scale mean of the
    upper tail is ``+φ(Φ⁻¹(p1)) / p1``. The classic score needs no placement, as the
    transform already leaves a one at ``1 − p1`` (ADR-0015 applied to the other
    boundary; #1169).

    :param fitted_values: transformed values on ``output_scale``, shape
        (years, time_steps) or (years, time_steps, ``*cells``)
    :param zero_mask: positions holding a zero (or, for Pearson Type III, a trace
        value, or for beta a one when ``upper``), broadcastable to ``fitted_values``
    :param probabilities_of_zero: probability mass of the boundary value per step
        (for Pearson Type III, ``p0`` plus the fitted mass below zero),
        broadcastable to ``fitted_values``
    :param zero_handling: the zero-handling mode
    :param output_scale: the scale ``fitted_values`` is on, one of ``OUTPUT_SCALES``
    :param upper: place the mass at 1 rather than the mass at 0
    :param movable: the steps a mode moves, where ``probabilities_of_zero`` does not
        decide that itself: Pearson Type III places within the enlarged zero mass,
        which can be 1, but moves wherever ``0 < p0 < 1``
    :return: the values with their boundary positions moved
    """
    if zero_handling == "classic":
        return fitted_values

    probabilities_of_zero = np.asarray(probabilities_of_zero, dtype=float)
    if movable is None:
        movable = (probabilities_of_zero > 0.0) & (probabilities_of_zero < 1.0)
    # a placeholder inside (0, 1) keeps the closed forms finite where no mass moves
    safe_probabilities = np.where(movable, probabilities_of_zero, 0.5)
    # the probability each mode places the value at: the centre of the mass, mirrored
    # into the top mass's half of the support for an upper placement
    if upper:
        position = 1.0 - safe_probabilities / 2.0
    else:
        position = safe_probabilities / 2.0
    zero_scores = _map_non_normal_scale(position, output_scale)
    if zero_scores is None and zero_handling == "center_of_mass":
        zero_scores = scipy.stats.norm.ppf(position)
    elif zero_scores is None:
        tail_scores = -scipy.stats.norm.pdf(scipy.stats.norm.ppf(safe_probabilities)) / safe_probabilities
        zero_scores = -tail_scores if upper else tail_scores

    placed: np.ndarray = np.where(zero_mask & movable, zero_scores, fitted_values)
    return placed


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


def _pearson_parameters_spatial(
    calibration_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Fit every (time step, cell) of a (years, time_steps, ``*cells``) block at once.

    The cell-axis counterpart of the per-time-step loop in ``pearson_parameters``:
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


def _calibration_block(
    values: np.ndarray,
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
) -> tuple[np.ndarray, int, CalibrationPeriod]:
    """
    Fold an input into (years, time_steps, ...) and slice out its calibration years.

    A three-or-more-dimensional input is read as an already folded time-major spatial
    block. The calibration data quality is checked, and warnings are emitted, here.

    :return: the calibration values, the number of time steps per year, and the
        Calibration Period the record allowed, which can differ from the one requested
    """
    if getattr(values, "ndim", 0) > 2:
        # a folded spatial block carries its periods along axis 1 already
        values = _validate_array(values, periodicity)
        time_steps_per_year = int(values.shape[1])
    else:
        values = reshape_values(values, periodicity)
        time_steps_per_year = validate_values_shape(values)
    period = resolve_calibration_period(
        data_start_year, values.shape[0], calibration_start_year, calibration_end_year, policy="clamp"
    )
    calibration_values = values[period.rows, ...]

    # check calibration data quality and emit warnings if needed
    _check_calibration_data_quality(
        calibration_values, period.start_year, period.end_year, (calibration_start_year, calibration_end_year)
    )
    return calibration_values, time_steps_per_year, period


def pearson_parameters(
    values: np.ndarray,
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    This function computes the probability of zero and Pearson Type III
    distribution parameters corresponding to an array of values.

    :param values: 2-D array of values, with each row representing a year
        containing either 12 values corresponding to the calendar months of
        that year, or 366 values corresponding to the days of the year
        (with Feb. 29th being an average of the Feb. 28th and Mar. 1st values for
        non-leap years) and assuming that the first value of the array is
        January of the initial year for an input array of monthly values or
        Jan. 1st of initial year for an input array daily values. A time-major
        spatial block already folded to (years, time_steps, ``*cells``) is also
        accepted, and then every cell is fitted in one pass; any
        three-or-more-dimensional input is read as that folded layout, so a
        time-major block must already be folded (``prepare_scaled`` owns that).
    :param data_start_year:
    :param calibration_start_year:
    :param calibration_end_year:
    :param periodicity: monthly or daily
    :return: four arrays of fitting values for the Pearson Type III
        distribution, with shape (12,) for monthly or (366,) for daily, or
        (time_steps, ``*cells``) for spatial input

        returned array 1: probability of zero
        returned array 2: first Pearson Type III distribution parameter (loc)
        returned array 3 :second Pearson Type III distribution parameter (scale)
        returned array 4: third Pearson Type III distribution parameter (skew)
    """
    log = _fit_logger(
        operation="pearson_parameters",
        distribution="pearson3",
        periodicity=str(periodicity),
        calibration_period=f"{calibration_start_year}-{calibration_end_year}",
    )
    log.info("distribution_fitting_started")

    calibration_values, time_steps_per_year, period = _calibration_block(
        values, data_start_year, calibration_start_year, calibration_end_year, periodicity
    )
    log = log.bind(calibration_period=f"{period.start_year}-{period.end_year}")

    native_fit = _native_pearson_parameters(calibration_values)
    if native_fit is not None:
        probabilities_of_zero, locs, scales, skews, failed_fitting_count = native_fit
        total_fitting_count = math.prod(calibration_values.shape[1:])
    elif calibration_values.ndim > 2:
        (
            probabilities_of_zero,
            locs,
            scales,
            skews,
            failed_fitting_count,
        ) = _pearson_parameters_spatial(calibration_values)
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

    # Check if we should warn about high failure rate using the fallback strategy
    if _default_fallback_strategy.should_warn_high_failure_rate(failed_fitting_count, total_fitting_count):
        _default_fallback_strategy.log_high_failure_rate(
            failure_count=failed_fitting_count,
            total_count=total_fitting_count,
            context="pearson_parameters computation",
        )
    elif failed_fitting_count:
        # the Rust and cell-axis fits write no per-step record, so without this a
        # failure below the high-failure-rate threshold would leave no diagnostic
        log.warning(
            "distribution_fitting_failures",
            failure_count=failed_fitting_count,
            total_count=total_fitting_count,
        )

    # check goodness-of-fit and emit warning if poor
    _check_goodness_of_fit_pearson(calibration_values, probabilities_of_zero, locs, scales, skews)

    log.info("distribution_fitting_completed", output_shape=str(probabilities_of_zero.shape))
    return probabilities_of_zero, locs, scales, skews


# +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


def _minimum_possible(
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


def _pearson_output_from_probabilities(
    probabilities: np.ndarray,
    output_scale: OutputScale,
    skew: np.ndarray,
    loc: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """
    Map fitted Pearson Type III cumulative probabilities onto the requested output scale.

    On the probability and bounded scales the fitted cumulative probability is
    the result, so the inverse-normal transform is skipped; on the normal scale
    the result is the normal distribution's quantile at each probability.

    :param probabilities: fitted cumulative probabilities, clipped to [0, 1]
    :param output_scale: one of ``compute.OUTPUT_SCALES``
    :param skew: first Pearson Type III parameter, for error context only
    :param loc: second Pearson Type III parameter, for error context only
    :param scale: third Pearson Type III parameter, for error context only
    """
    scaled = _map_non_normal_scale(probabilities, output_scale)
    if scaled is not None:
        return scaled

    try:
        result: np.ndarray = scipy.stats.norm.ppf(probabilities)
        return result
    except (ValueError, RuntimeError, FloatingPointError) as e:
        raise DistributionFittingError(
            f"Normal distribution inverse CDF (ppf) computation failed during Pearson transformation: {e}",
            distribution_name="pearson3",
            input_shape=probabilities.shape,
            parameters={
                "probabilities": _summarize_array(probabilities, "probabilities"),
                "skew": _summarize_array(skew, "skew"),
                "loc": _summarize_array(loc, "loc"),
                "scale": _summarize_array(scale, "scale"),
            },
            suggestion="Try using gamma distribution instead",
            underlying_error=e,
        ) from e


def _pearson_cdf(values: np.ndarray, skew: np.ndarray, loc: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The Pearson Type III CDF, from the Rust kernel when it can take the inputs."""
    cdf_values = _native_pearson_cdf(values=values, skew=skew, loc=loc, scale=scale)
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
                "skew": _summarize_array(skew, "skew"),
                "loc": _summarize_array(loc, "loc"),
                "scale": _summarize_array(scale, "scale"),
                "values": _summarize_array(values, "values"),
            },
            suggestion="Try using gamma distribution instead",
            underlying_error=e,
        ) from e


def _pearson_zero_mass(
    probabilities_of_zero: np.ndarray,
    loc: np.ndarray,
    scale: np.ndarray,
    skew: np.ndarray,
    dtype: "np.typing.DTypeLike" = np.float64,
) -> np.ndarray:
    """The Pearson Type III zero mass ``m = p0 + (1 - p0) F(0)`` (ADR-0015, decision 10).

    ``F(0)`` is the fitted mass below zero, which joins the point mass. It is the probability the
    transform scores a zero at, from the same CDF, except that a classic zero at a support limit is pinned
    to the limit instead. ``m = p0`` where there is no usable fit to give an ``F(0)``. The sum is held at 1,
    which a float32 ``p0`` can round past. ``dtype`` is the values' dtype: the transform scores its zeros there, and
    float32 values are also what keeps its CDF off the native kernel.
    """
    p0 = np.asarray(probabilities_of_zero)
    # One row of columns is the layout the native kernel takes. The full (period, cell) parameters share the
    # array's rank, so the kernel would decline them, and F(0) would then come from SciPy while the transform's
    # F(0) comes from Rust, whose agreement is only contracted to 1e-10.
    columns = (1, p0.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        below_zero = np.nan_to_num(
            _pearson_cdf(
                values=np.zeros(columns, dtype=dtype),
                skew=np.reshape(np.broadcast_to(np.asarray(skew), p0.shape), columns),
                loc=np.reshape(np.broadcast_to(np.asarray(loc), p0.shape), columns),
                scale=np.reshape(np.broadcast_to(np.asarray(scale), p0.shape), columns),
            )
        ).reshape(p0.shape)
    below_zero = np.where(np.isfinite(skew) & np.isfinite(loc) & np.isfinite(scale), below_zero, 0.0)
    result: np.ndarray = np.minimum(p0 + (1.0 - p0) * below_zero, 1.0)
    return result


def _pearson_fit(
    values: np.ndarray,
    probabilities_of_zero: np.ndarray,
    skew: np.ndarray,
    loc: np.ndarray,
    scale: np.ndarray,
    output_scale: OutputScale = "normal",
    zero_handling: ZeroHandling = "classic",
) -> np.ndarray:
    """
    Perform fitting of an array of values to a Pearson Type III distribution
    as described by the Pearson Type III parameters and probability of zero arguments.

    :param values: an array of values to fit to the Pearson Type III
        distribution described by the skew, loc, and scale
    :param probabilities_of_zero: probability that the value is zero
    :param skew: first Pearson Type III parameter, the skew of the distribution
    :param loc: second Pearson Type III parameter, the loc of the distribution
    :param scale: third Pearson Type III parameter, the scale of the distribution
    :param output_scale: one of ``compute.OUTPUT_SCALES``; "probability" returns the
        fitted cumulative probability and "bounded" returns ``2p - 1``, both without
        the inverse-normal transform
    :param zero_handling: where a zero or trace value (below 0.0005, where the
        probability of zero is positive) is placed within the zero mass, which is
        the probability of zero plus the fitted mass below zero; a non-classic mode
        overrides the support-limit masks at those positions
    """

    # only fit to the distribution if the values array is valid/not missing
    if np.all(np.isnan(values)):
        return values

    # This is a misnomer of sorts. For positively skewed Pearson Type III
    # distributions, there is a hard lower limit. For negatively skewed
    # distributions, the limit is on the upper end.
    minimums_possible = _minimum_possible(skew, loc, scale)
    minimums_mask = (values <= minimums_possible) & (skew >= 0)
    maximums_mask = (values >= minimums_possible) & (skew < 0)

    # Not sure what the logic is here given that the inputs aren't
    # standardized values and Pearson III distributions could handle
    # these sorts of values just fine given the proper parameters.
    zero_mask = np.asarray((values < 0.0005) & (probabilities_of_zero > 0.0))
    trace_mask = np.logical_and((values < 0.0005), (probabilities_of_zero <= 0.0))

    # a zero position is scored at exactly zero, where the CDF is the fitted mass
    # below zero; the copy, made only where there is one to score, leaves the caller's
    # array alone. asanyarray keeps a masked array and unwraps a DataArray, which a
    # 2-D boolean mask cannot assign into
    has_zeros = np.any(zero_mask)
    if has_zeros:
        values = np.asanyarray(values).copy()
        values[zero_mask] = 0.0

    values = _pearson_cdf(values=values, skew=skew, loc=loc, scale=scale)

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
            zero_masses = np.minimum(probabilities_of_zero + (1.0 - probabilities_of_zero) * below_zero, 1.0)

    # The normal-scale sentinels keep norm.ppf finite just inside the
    # distribution's support boundaries, where the CDF is exactly 0 or 1.
    # On the probability scales the computed CDF is the result, so the
    # boundaries are pinned to 0 and 1 instead of nudged inward (which would
    # report a probability the fitted distribution never assigns).
    if output_scale == "normal":
        values[trace_mask] = 0.0005
        values[minimums_mask] = 0.0005
        values[maximums_mask] = 0.9995
    else:
        values[minimums_mask] = 0.0
        values[maximums_mask] = 1.0

    if np.all(np.isnan(values)):
        return values

    # calculate the probability value, clipped between 0 and 1
    probabilities = np.clip(
        (probabilities_of_zero + ((1.0 - probabilities_of_zero) * values)),
        0.0,
        1.0,
    )
    fitted_values = _pearson_output_from_probabilities(probabilities, output_scale, skew, loc, scale)

    # a non-classic mode moves the zero and trace positions, overriding the
    # support-limit masks there (ADR-0015, decision 2)
    if zero_masses is not None:
        fitted_values = _place_zeros(
            fitted_values=fitted_values,
            zero_mask=zero_mask,
            probabilities_of_zero=zero_masses,
            zero_handling=zero_handling,
            output_scale=output_scale,
            movable=(probabilities_of_zero > 0.0) & (probabilities_of_zero < 1.0),
        )

    result: np.ndarray = fitted_values
    return result


def _validate_pearson_parameter_cells(
    values: np.ndarray, named_parameters: tuple[tuple[str, np.ndarray | None], ...]
) -> None:
    """Reject pre-computed Pearson parameters whose period or cell axes do not match a block."""
    period_length = values.shape[1]
    cells = values.shape[2:]
    for name, parameter in named_parameters:
        if parameter is None:
            continue
        parameter = np.asarray(parameter)
        if parameter.ndim == 0:
            raise ValueError(
                f"Fitting parameter '{name}' has shape {parameter.shape}, which must carry "
                f"the period length {period_length}"
            )
        if parameter.ndim == 1:
            if parameter.shape[0] != period_length:
                raise ValueError(
                    f"Fitting parameter '{name}' has shape {parameter.shape}, which must carry "
                    f"the period length {period_length}"
                )
        elif parameter.ndim > 1 and (parameter.shape[0] != period_length or parameter.shape[1:] != cells):
            raise ValueError(
                f"Fitting parameter '{name}' has shape {parameter.shape}, which must carry the "
                f"block's period length {period_length} and cell dimensions {cells}"
            )


def _is_all_missing_input(
    values: np.ndarray,
    distribution: Distribution,
    periodicity: Periodicity,
    fitting_params: dict[str, Any] | None,
) -> bool:
    """Report an all-missing parametric input, validating its shape and supplied set first."""
    kind = distribution.value
    if kind == "empirical":
        return False
    try:
        all_missing = is_all_missing(values)
    except TypeError:
        # Preserve parameter-error precedence for unsupported input dtypes without
        # validating a numeric fit twice on the ordinary path.
        if kind != "gamma" and fitting_params is not None:
            FittedDistribution.validate_supplied(_validate_array(values, periodicity), distribution, fitting_params)
        raise
    if all_missing and kind != "gamma":
        validated = _validate_array(values, periodicity)
        if fitting_params is not None:
            FittedDistribution.validate_supplied(validated, distribution, fitting_params)
    return all_missing


def _prepare_transform(
    values: np.ndarray,
    distribution: Distribution,
    periodicity: Periodicity,
    output_scale: OutputScale,
    zero_handling: ZeroHandling,
    fitting_params: dict[str, Any] | None = None,
) -> tuple[np.ndarray | None, BoundLogger]:
    """Prepare one transform; None preserves the adapter's original all-missing input."""
    validate_output_scale(output_scale)
    _validate_zero_handling(zero_handling)
    kind = distribution.value
    if kind == "gamma":
        _validate_hourly_distribution(periodicity, distribution)
    log = _logger.bind(
        operation=f"transform_fitted_{kind}",
        output_scale=output_scale,
        distribution="pearson3" if kind == "pearson" else kind,
        periodicity=str(periodicity),
        input_shape=str(values.shape),
    )
    log.info("distribution_transform_started")
    if kind != "gamma":
        _validate_hourly_distribution(periodicity, distribution)

    # Gamma historically returns before shape and parameter validation. The other
    # parametric adapters reject invalid supplied sets even on an all-missing input.
    # Every adapter rejects an invalid periodicity, all-missing input included.
    _require_periodicity(periodicity, f"transform_fitted_{kind}", values.ndim)
    if _is_all_missing_input(values, distribution, periodicity, fitting_params):
        return None, log

    # Pearson keeps its established masked-array semantics; the other kernels read NaN.
    if kind != "pearson" and np.ma.isMaskedArray(values):
        values = np.ma.filled(values.astype(float), np.nan)
    prepared = _validate_array(values, periodicity)
    if kind == "beta":
        # a supplied-parameter error precedes the support error, and the resolver's
        # inferred boundary-mass checks follow it; validating the supplied set here
        # lets _transform_fitted tell the resolver to skip its own validation
        if fitting_params is not None:
            FittedDistribution.validate_supplied(
                prepared, distribution, _normalize_fitting_params(fitting_params) or {}
            )
        # support is a property of the observations, so it must fail before a missing
        # boundary mass is counted into a mass-sum error during resolution
        _validate_beta_support(prepared)
    return prepared, log


def _transform_fitted(
    values: np.ndarray,
    distribution: Distribution,
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
    fitting_params: dict[str, Any],
    output_scale: OutputScale,
    zero_handling: ZeroHandling = "classic",
    pool_window_days: int = 0,
    scale: int = 1,
) -> np.ndarray:
    """Resolve a public adapter's fit once and transform its prepared values."""
    prepared, log = _prepare_transform(values, distribution, periodicity, output_scale, zero_handling, fitting_params)
    if prepared is None:
        return values
    fitted = FittedDistribution.resolve(
        prepared,
        distribution,
        data_start_year,
        calibration_start_year,
        calibration_end_year,
        periodicity,
        fitting_params,
        _validated=distribution.value == "beta",
        pool_window_days=pool_window_days,
        scale=scale,
    )
    return fitted._transform_prepared(prepared, output_scale, zero_handling, log)


def transform_fitted_pearson(
    values: np.ndarray,
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
    probabilities_of_zero: np.ndarray | None = None,
    locs: np.ndarray | None = None,
    scales: np.ndarray | None = None,
    skews: np.ndarray | None = None,
    output_scale: OutputScale = "normal",
    *,
    zero_handling: ZeroHandling = "classic",
) -> np.ndarray:
    """
    Fit values to a Pearson Type III distribution and transform the values
    to corresponding normalized sigmas.

    :param values: 2-D array of values, with each row representing a year containing
                   twelve columns representing the respective calendar months,
                   or 366 columns representing days as if all years were leap years.
                   A time-major spatial block already folded to
                   (years, time_steps, ``*cells``) is also accepted; any
                   three-or-more-dimensional input is read as that folded layout.
    :param data_start_year: the initial year of the input values array
    :param calibration_start_year: the initial year to use for the calibration period
    :param calibration_end_year: the final year to use for the calibration period
    :param periodicity: the periodicity of the time series represented by the input
                        data, valid/supported values are 'monthly' and 'daily'
                        'monthly' indicates an array of monthly values, assumed
                        to span full years, i.e. the first value corresponds
                        to January of the initial year and any missing final
                        months of the final year filled with NaN values,
                        with size == # of years * 12
                        'daily' indicates an array of full years of daily values
                        with 366 days per year, as if each year were a leap year
                        and any missing final months of the final year filled
                        with NaN values, with array size == (# years * 366)
    :param probabilities_of_zero: pre-computed probabilities of zero for each
        month or day of the year
    :param locs: pre-computed loc values for each month or day of the year
    :param scales: pre-computed scale values for each month or day of the year
    :param skews: pre-computed skew values for each month or day of the year
    :param output_scale: one of ``compute.OUTPUT_SCALES``; "probability" returns the
        fitted cumulative probability, "bounded" returns ``2p - 1``, and "normal"
        (the default) returns the standard-normal z-score
    :param zero_handling: where a zero or trace value (below 0.0005, where the
        probability of zero is positive) is placed within the zero mass
        ``m = p0 + (1 - p0) F(0)``, where ``F(0)`` is the fitted mass below zero
        (0 where the fitted support starts at or above zero):
        ``"classic"`` (the default) scores it ``Φ⁻¹(m)`` unless a support-limit
        mask overrides that score, ``"center_of_mass"`` ``Φ⁻¹(m / 2)``, and
        ``"mean_zero"`` ``−φ(Φ⁻¹(m)) / m``. Only steps whose effective ``p0``
        itself satisfies ``0 < p0 < 1`` are moved, including where ``m = 1``; a
        step whose fit failed, for example with fewer than four non-zero
        calibration values, has ``p0`` reset to 0 and keeps the classic score. A
        moved position overrides the support-limit masks. Trace values move
        although ``p0`` counts only exact zeros, so the modes' mean properties are
        approximate on this path. On the probability and bounded scales both
        non-classic modes place it at ``m / 2``. See ADR-0015.
    :return: 2-D array of transformed/fitted values, corresponding in size
             and shape of the input array
    :rtype: numpy.ndarray of floats
    :raises ValueError: if ``zero_handling`` is not one of the three modes, or the
        Pearson Type III parameter set is partial or does not carry the period (and
        cell) axes
    """
    return _transform_fitted(
        values,
        Distribution.pearson,
        data_start_year,
        calibration_start_year,
        calibration_end_year,
        periodicity,
        {"prob_zero": probabilities_of_zero, "loc": locs, "scale": scales, "skew": skews},
        output_scale,
        zero_handling,
    )


def _check_calibration_data_quality(
    calibration_values: np.ndarray,
    calibration_start_year: int,
    calibration_end_year: int,
    requested_years: tuple[int, int],
) -> None:
    """
    Check calibration period data quality and emit warnings if issues are detected.

    Emits warnings for:
    1. A requested period the record clamped to other years
    2. Short calibration period (< MIN_CALIBRATION_YEARS)
    3. Excessive missing data (> MISSING_DATA_THRESHOLD)

    :param calibration_values: Calibration data array with shape (years, time_steps)
    :param calibration_start_year: Start year of the calibration period the fit uses
    :param calibration_end_year: End year of the calibration period the fit uses (inclusive)
    :param requested_years: the (start, end) years the caller asked for (#1050)
    """
    if not _FIT_WARNINGS_ENABLED.get():
        return
    # a window the record did not cover is fitted as other years than the ones requested
    if requested_years != (calibration_start_year, calibration_end_year):
        used = (calibration_start_year, calibration_end_year)
        warnings.warn(
            CalibrationPeriodClampedWarning(
                f"Calibration period {requested_years[0]}-{requested_years[1]} is not covered by "
                f"the record, so the fit used {used[0]}-{used[1]} instead.",
                requested_years=requested_years,
                effective_years=used,
            ),
            stacklevel=3,
        )

    # check calibration period length
    actual_years = (calibration_end_year - calibration_start_year) + 1
    if actual_years < MIN_CALIBRATION_YEARS:
        message = (
            f"Calibration period is {actual_years} years, which is shorter than the "
            f"recommended minimum of {MIN_CALIBRATION_YEARS} years. "
            f"Shorter periods may not capture the full range of climate variability."
        )
        warning = ShortCalibrationWarning(
            message,
            actual_years=actual_years,
            required_years=MIN_CALIBRATION_YEARS,
        )
        warnings.warn(warning, stacklevel=3)

    # check for excessive missing data
    total_values = calibration_values.size
    if total_values > 0:
        missing_count = int(np.count_nonzero(np.isnan(calibration_values)))
        missing_ratio = missing_count / total_values
        if missing_ratio > MISSING_DATA_THRESHOLD:
            message = (
                f"Calibration period has {missing_ratio:.1%} missing data, which exceeds the "
                f"recommended threshold of {MISSING_DATA_THRESHOLD:.1%}. High missing data rates "
                f"may reduce the reliability of distribution fitting."
            )
            missing_data_warning = MissingDataWarning(
                message,
                missing_ratio=missing_ratio,
                threshold=MISSING_DATA_THRESHOLD,
            )
            warnings.warn(missing_data_warning, stacklevel=3)


@functools.lru_cache(maxsize=32)
def _ks_critical_value(sample_size: int) -> float:
    """Critical Kolmogorov-Smirnov D statistic at the goodness-of-fit threshold.

    Args:
        sample_size: Number of valid values in the tested sample.

    Returns:
        The D statistic above which the fit is considered poor.
    """
    return float(scipy.stats.kstwo.isf(GOODNESS_OF_FIT_P_VALUE_THRESHOLD, sample_size))


def _ks_d_statistic(
    sorted_values: np.ndarray,
    cdf_values: np.ndarray,
) -> float:
    """Kolmogorov-Smirnov D statistic for a sample and its fitted CDF values.

    The statistic is computed directly rather than through ``scipy.stats.kstest``,
    whose argument-dispatch machinery dominates the runtime when the check runs once
    per grid cell.

    Args:
        sorted_values: Ascending valid sample values.
        cdf_values: Fitted CDF evaluated at ``sorted_values``.

    Returns:
        The largest absolute difference between the empirical and fitted CDFs.
    """
    sample_size = sorted_values.size
    ranks = np.arange(1, sample_size + 1)
    return float(
        max(
            np.max(ranks / sample_size - cdf_values),
            np.max(cdf_values - (ranks - 1) / sample_size),
        )
    )


def _ks_poor_fit_p_value(
    sorted_values: np.ndarray,
    cdf_values: np.ndarray,
) -> float | None:
    """Kolmogorov-Smirnov p-value for a sample, returned only when the fit is poor.

    The D statistic is computed directly rather than through ``scipy.stats.kstest``,
    whose argument-dispatch machinery dominates the runtime of this check when it runs
    once per grid cell. Clearly acceptable fits skip the exact p-value calculation.
    Candidate poor fits and values near the critical D value defer to SciPy.

    Args:
        sorted_values: Ascending valid sample values.
        cdf_values: Fitted CDF evaluated at ``sorted_values``.

    Returns:
        The p-value when it falls below the goodness-of-fit threshold, otherwise None.
    """
    sample_size = sorted_values.size
    d_statistic = _ks_d_statistic(sorted_values, cdf_values)
    critical_value = _ks_critical_value(sample_size)
    critical_tolerance = 0.0
    if np.issubdtype(sorted_values.dtype, np.floating):
        critical_tolerance = float(np.finfo(sorted_values.dtype).eps)
    if d_statistic < critical_value - critical_tolerance:
        return None

    p_value = _ks_exact_p_value(sorted_values, cdf_values)
    return float(p_value) if p_value < GOODNESS_OF_FIT_P_VALUE_THRESHOLD else None


def _ks_exact_p_value(sorted_values: np.ndarray, cdf_values: np.ndarray) -> Any:
    """Exact Kolmogorov-Smirnov p-value for a sample and its fitted CDF values.

    Shared by the goodness-of-fit warnings and the fit-diagnostics surface, so both
    report the same test. The value is returned unwrapped, so a caller's threshold
    comparison keeps SciPy's version-specific dtype handling.
    """
    return scipy.stats.kstest(sorted_values, lambda _: cdf_values).pvalue


def _warn_poor_fit(
    poor_fits: list[tuple[int, float]], distribution: Distribution, total_steps: int, *, spatial: bool = False
) -> None:
    """Emit one warning with at most five examples for a scalar or spatial fit."""
    if not poor_fits:
        return
    example_text = ", ".join(f"step {idx} (p={p:.4f})" for idx, p in poor_fits[:5])
    if len(poor_fits) > 5:
        example_text += f", and {len(poor_fits) - 5} more"
    label = "Gamma" if distribution is Distribution.gamma else "Pearson Type III"
    unit = "time step/cell combinations" if spatial else "time steps"
    message = (
        f"{label} distribution shows poor goodness-of-fit for {len(poor_fits)} of "
        f"{total_steps} {unit} (p < {GOODNESS_OF_FIT_P_VALUE_THRESHOLD}). "
        f"Examples: {example_text}. Consider using a different distribution or "
        f"investigating data quality issues."
    )
    warning = GoodnessOfFitWarning(
        message,
        distribution_name="gamma" if distribution is Distribution.gamma else "pearson3",
        threshold=GOODNESS_OF_FIT_P_VALUE_THRESHOLD,
        poor_fit_count=len(poor_fits),
        total_steps=total_steps,
    )
    warnings.warn(warning, stacklevel=4)


def _native_statistic_accepts(
    *,
    native_statistics: np.ndarray,
    time_step_index: int,
    valid_values: np.ndarray,
) -> bool:
    """Whether the native D statistic clearly accepts the fit, so SciPy's p-value can be skipped.

    Candidates and near-boundary statistics return False and keep SciPy's exact
    decision and warning text.

    :param native_statistics: The batched native D statistic per time step
    :param time_step_index: The time step under test
    :param valid_values: The time step's sample, after NaNs (and zeros for Pearson) are dropped
    """
    critical = _ks_critical_value(sample_size=len(valid_values))
    parity_margin = 1e-10 * (1.0 + abs(critical)) + np.finfo(valid_values.dtype).eps
    return bool(native_statistics[time_step_index] < critical - parity_margin)


def _gamma_step_p_value(
    *,
    calibration_values: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
    time_step_index: int,
    native_statistics: np.ndarray | None,
) -> float | None:
    """The Kolmogorov-Smirnov p-value of one time step's gamma fit when the fit is poor, else None.

    A step with no valid values or unusable parameters is skipped. A failure while
    testing the step is ignored, as the check never raises on a bad fit; that covers
    the native acceptance test too, which keeps the exception scope of the loop this
    was extracted from.

    :param calibration_values: Calibration data with shape (years, time_steps)
    :param alphas: Shape parameters for gamma distribution
    :param betas: Scale parameters for gamma distribution
    :param time_step_index: The time step under test
    :param native_statistics: The batched native D statistics, or None to use SciPy for every step
    """
    time_step_values = calibration_values[:, time_step_index]
    # remove NaN values for KS test
    valid_values = time_step_values[~np.isnan(time_step_values)]
    if len(valid_values) == 0:
        return None

    alpha = alphas[time_step_index]
    beta = betas[time_step_index]
    # skip if parameters are invalid
    if not (np.isfinite(alpha) and np.isfinite(beta) and alpha > 0 and beta > 0):
        return None

    # perform Kolmogorov-Smirnov test
    try:
        if native_statistics is not None and _native_statistic_accepts(
            native_statistics=native_statistics, time_step_index=time_step_index, valid_values=valid_values
        ):
            return None
        sorted_values = np.sort(valid_values)
        # the regularized lower incomplete gamma function is the gamma CDF
        return _ks_poor_fit_p_value(
            sorted_values=sorted_values,
            cdf_values=scipy.special.gammainc(float(alpha), sorted_values.astype(float) / float(beta)),
        )
    except Exception:
        # ignore fitting errors during goodness-of-fit check
        return None


def _check_goodness_of_fit_gamma(
    calibration_values: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
) -> None:
    """
    Check goodness-of-fit for gamma distribution and emit aggregated warning if poor.

    Performs Kolmogorov-Smirnov tests for each time step and aggregates
    poor fits into a single warning to avoid flooding users with warnings.
    Spatial arrays with shape (years, time_steps, ...) evaluate one vectorized D
    statistic per time step across every cell, so the check costs no Python call
    per cell; only cells whose statistic reaches the critical value defer to
    SciPy for an exact p-value.

    :param calibration_values: Calibration data with shape (years, time_steps) or
        (years, time_steps, ...) for spatial input
    :param alphas: Shape parameters for gamma distribution
    :param betas: Scale parameters for gamma distribution
    """
    if not _FIT_WARNINGS_ENABLED.get():
        return
    if calibration_values.ndim > 2:
        _check_goodness_of_fit_gamma_spatial(calibration_values, alphas, betas)
        return

    native_statistics = _native_gamma_ks_statistics(calibration_values, alphas, betas)
    time_steps = calibration_values.shape[1]
    poor_fit_steps = []

    for time_step_index in range(time_steps):
        p_value = _gamma_step_p_value(
            calibration_values=calibration_values,
            alphas=alphas,
            betas=betas,
            time_step_index=time_step_index,
            native_statistics=native_statistics,
        )
        if p_value is not None:
            poor_fit_steps.append((time_step_index, p_value))

    _warn_poor_fit(poor_fit_steps, Distribution.gamma, time_steps)


def _spatial_poor_fits(
    sorted_values: np.ndarray,
    valid_counts: np.ndarray,
    valid_positions: np.ndarray,
    cdf_values: np.ndarray,
    critical_tolerance: float,
    candidate_cdf: Callable[[np.ndarray, tuple[int, ...]], np.ndarray],
) -> list[tuple[int, float]]:
    """Poorly fitting (time step, cell) candidates and their exact p-values.

    The D statistic is a maximum over the ranked sample positions, evaluated for
    every (time step, cell) at once; positions beyond a cell's valid count and
    samples whose fitted parameters are invalid fall outside the comparison,
    matching the per-series check's own guards.

    :param sorted_values: Ascending calibration values, shaped (years, time_steps, ...)
    :param valid_counts: Per-cell valid sample count, shaped (time_steps, ...)
    :param valid_positions: Mask of positions inside a cell's valid sample with usable parameters
    :param cdf_values: Fitted CDF at ``sorted_values``, same shape
    :param critical_tolerance: Epsilon slack when comparing the D statistic to the critical value
    :param candidate_cdf: CDF for one candidate's sorted column and candidate index
    :return: The (time step index, p-value) pairs that fail the goodness-of-fit check
    """
    ranks = np.arange(1, sorted_values.shape[0] + 1).reshape((-1,) + (1,) * (sorted_values.ndim - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        upper = np.where(valid_positions, ranks / valid_counts - cdf_values, -np.inf)
        lower = np.where(valid_positions, cdf_values - (ranks - 1) / valid_counts, -np.inf)
    d_statistics = np.maximum(np.max(upper, axis=0), np.max(lower, axis=0))

    # critical values depend on the per-cell valid count, so evaluate the cached
    # exact statistic once per distinct count rather than once per cell
    critical_values = np.full(valid_counts.shape, np.inf)
    for valid_count in np.unique(valid_counts):
        if valid_count > 0:
            critical_values[valid_counts == valid_count] = _ks_critical_value(int(valid_count))

    candidates = np.nonzero(d_statistics >= critical_values - critical_tolerance)
    poor_fits: list[tuple[int, float]] = []
    for candidate in zip(*candidates, strict=True):
        step_index = int(candidate[0])
        valid_count = int(valid_counts[candidate])
        sorted_column = sorted_values[(slice(0, valid_count),) + candidate]
        try:
            p_value = _ks_poor_fit_p_value(sorted_column, candidate_cdf(sorted_column, candidate))
        except Exception:
            # ignore fitting errors during goodness-of-fit check, as the per-series path does
            continue
        if p_value is not None:
            poor_fits.append((step_index, p_value))
    return poor_fits


def _check_goodness_of_fit_gamma_spatial(
    calibration_values: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
) -> None:
    """
    Gamma goodness-of-fit check across every cell of a (years, time_steps, ...) array.

    :param calibration_values: Calibration data with shape (years, time_steps, ...)
    :param alphas: Shape parameters, with shape (time_steps, ...)
    :param betas: Scale parameters, with shape (time_steps, ...)

    Peak memory is a few O(years x time_steps x cells) temporaries, so spatial blocks
    decide the footprint: chunk large grids rather than passing one dense block.
    """
    num_years = calibration_values.shape[0]
    time_steps = calibration_values.shape[1]
    cell_count = int(np.prod(calibration_values.shape[2:], dtype=np.intp))

    # NaN values sort last, so each cell's valid sample leads along the year axis
    sorted_values = np.sort(calibration_values, axis=0)
    valid_counts = np.count_nonzero(~np.isnan(calibration_values), axis=0)

    ranks = np.arange(1, num_years + 1).reshape((-1,) + (1,) * (calibration_values.ndim - 1))
    valid_positions = (ranks <= valid_counts) & np.isfinite(alphas[np.newaxis]) & np.isfinite(betas[np.newaxis])
    valid_positions &= (alphas[np.newaxis] > 0) & (betas[np.newaxis] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        # the float64 casts match the per-series check's arithmetic
        cdf_values = scipy.special.gammainc(
            alphas[np.newaxis].astype(float),
            sorted_values.astype(float) / betas[np.newaxis].astype(float),
        )
    critical_tolerance = 0.0
    if np.issubdtype(calibration_values.dtype, np.floating):
        critical_tolerance = float(np.finfo(calibration_values.dtype).eps)
    poor_fits = _spatial_poor_fits(
        sorted_values,
        valid_counts,
        valid_positions,
        cdf_values,
        critical_tolerance,
        lambda column, candidate: scipy.special.gammainc(
            float(alphas[candidate]),
            column.astype(float) / float(betas[candidate]),
        ),
    )

    _warn_poor_fit(poor_fits, Distribution.gamma, time_steps * cell_count, spatial=True)


def _native_gamma_ks_statistics(values: np.ndarray, alphas: np.ndarray, betas: np.ndarray) -> np.ndarray | None:
    """Batched CDF and D statistics, or None where Python keeps the check."""
    if (
        values.ndim != 2
        or not _native_float64(values, alphas, betas)
        or any(parameter.shape != (values.shape[1],) for parameter in (alphas, betas))
        # Rust cannot emit SciPy's caller-requested special-function diagnostics.
        or any(policy != "ignore" for name, policy in scipy.special.geterr().items() if name != "memory")
    ):
        return None
    native = _native_backend.kernels(_native, "gamma_ks_statistics")
    if native is None:
        return None
    statistics: np.ndarray = native.gamma_ks_statistics(values, alphas, betas)
    return statistics


def _gamma_ks_statistics(values: np.ndarray, alphas: np.ndarray, betas: np.ndarray) -> np.ndarray:
    """Native statistics and retained SciPy oracle, shared with parity checks."""
    native = _native_gamma_ks_statistics(values, alphas, betas)
    if native is not None:
        return native
    result = np.full(values.shape[1], np.nan)
    for column in range(values.shape[1]):
        alpha, beta = alphas[column], betas[column]
        if not (np.isfinite(alpha) and np.isfinite(beta) and alpha > 0 and beta > 0):
            continue
        sample = values[:, column]
        sample = np.sort(sample[~np.isnan(sample)])
        if sample.size:
            result[column] = _ks_d_statistic(
                sample, scipy.special.gammainc(float(alpha), sample.astype(float) / float(beta))
            )
    return result


def _native_pearson_ks_statistics(
    values: np.ndarray, locs: np.ndarray, scales: np.ndarray, skews: np.ndarray
) -> np.ndarray | None:
    """Batched CDF and D statistics, or None where Python keeps the check."""
    if (
        values.ndim != 2
        or not _native_float64(values, locs, scales, skews)
        or any(parameter.shape != (values.shape[1],) for parameter in (locs, scales, skews))
        or np.any(np.abs(values) > 1e100)
    ):
        return None
    native = _native_backend.kernels(_native, "pearson_ks_statistics")
    # Rust cannot emit SciPy's caller-requested special-function diagnostics.
    if native is None or any(policy != "ignore" for name, policy in scipy.special.geterr().items() if name != "memory"):
        return None
    statistics: np.ndarray = native.pearson_ks_statistics(values, skews, locs, scales)
    return statistics


def _pearson_ks_statistics(values: np.ndarray, locs: np.ndarray, scales: np.ndarray, skews: np.ndarray) -> np.ndarray:
    """Native statistics and retained SciPy oracle, shared with parity checks."""
    native = _native_pearson_ks_statistics(values, locs, scales, skews)
    if native is not None:
        return native
    result = np.full(values.shape[1], np.nan)
    for column in range(values.shape[1]):
        loc, scale, skew = locs[column], scales[column], skews[column]
        if not (np.isfinite(loc) and np.isfinite(scale) and np.isfinite(skew) and scale > 0):
            continue
        sample = values[:, column]
        sample = np.sort(sample[~np.isnan(sample) & (sample != 0)])
        if sample.size:
            result[column] = _ks_d_statistic(sample, scipy.stats.pearson3.cdf(sample, skew, loc=loc, scale=scale))
    return result


def _pearson_step_p_value(
    *,
    calibration_values: np.ndarray,
    locs: np.ndarray,
    scales: np.ndarray,
    skews: np.ndarray,
    time_step_index: int,
    native_statistics: np.ndarray | None,
) -> float | None:
    """The Kolmogorov-Smirnov p-value of one time step's Pearson Type III fit when the fit is poor, else None.

    A step with unusable parameters or no valid values is skipped. Unlike the gamma
    check, the native acceptance test sits outside the exception handler, so a
    failure there propagates; only the SciPy test is guarded.

    :param calibration_values: Calibration data with shape (years, time_steps)
    :param locs: Location parameters for Pearson Type III distribution
    :param scales: Scale parameters for Pearson Type III distribution
    :param skews: Skewness parameters for Pearson Type III distribution
    :param time_step_index: The time step under test
    :param native_statistics: The batched native D statistics, or None to use SciPy for every step
    """
    time_step_values = calibration_values[:, time_step_index]
    loc = locs[time_step_index]
    scale = scales[time_step_index]
    skew = skews[time_step_index]

    # skip if parameters are invalid; a failed fit, marked by all-zero parameters, has scale == 0
    if not (np.isfinite(loc) and np.isfinite(scale) and np.isfinite(skew) and scale > 0):
        return None

    # filter out NaN and zero values for non-zero distribution
    valid_values = time_step_values[~np.isnan(time_step_values) & (time_step_values != 0)]
    if len(valid_values) == 0:
        return None

    if native_statistics is not None and _native_statistic_accepts(
        native_statistics=native_statistics, time_step_index=time_step_index, valid_values=valid_values
    ):
        return None

    # perform Kolmogorov-Smirnov test
    try:
        sorted_values = np.sort(valid_values)
        return _ks_poor_fit_p_value(
            sorted_values=sorted_values,
            cdf_values=scipy.stats.pearson3.cdf(sorted_values, skew, loc=loc, scale=scale),
        )
    except Exception:
        # ignore fitting errors during goodness-of-fit check
        return None


def _check_goodness_of_fit_pearson(
    calibration_values: np.ndarray,
    probabilities_of_zero: np.ndarray,
    locs: np.ndarray,
    scales: np.ndarray,
    skews: np.ndarray,
) -> None:
    """
    Check goodness-of-fit for Pearson Type III distribution and emit aggregated warning if poor.

    Performs Kolmogorov-Smirnov tests for each time step and aggregates
    poor fits into a single warning to avoid flooding users with warnings.

    :param calibration_values: Calibration data with shape (years, time_steps),
        or (years, time_steps, ...) for spatial input
    :param probabilities_of_zero: Probability of zero for each time step
    :param locs: Location parameters for Pearson Type III distribution
    :param scales: Scale parameters for Pearson Type III distribution
    :param skews: Skewness parameters for Pearson Type III distribution
    """
    if not _FIT_WARNINGS_ENABLED.get():
        return
    if calibration_values.ndim > 2:
        _check_goodness_of_fit_pearson_spatial(calibration_values, probabilities_of_zero, locs, scales, skews)
        return

    native_statistics = _native_pearson_ks_statistics(calibration_values, locs, scales, skews)
    time_steps = calibration_values.shape[1]
    poor_fit_steps = []

    for time_step_index in range(time_steps):
        p_value = _pearson_step_p_value(
            calibration_values=calibration_values,
            locs=locs,
            scales=scales,
            skews=skews,
            time_step_index=time_step_index,
            native_statistics=native_statistics,
        )
        if p_value is not None:
            poor_fit_steps.append((time_step_index, p_value))

    _warn_poor_fit(poor_fit_steps, Distribution.pearson, time_steps)


def _check_goodness_of_fit_pearson_spatial(
    calibration_values: np.ndarray,
    probabilities_of_zero: np.ndarray,
    locs: np.ndarray,
    scales: np.ndarray,
    skews: np.ndarray,
) -> None:
    """
    Pearson Type III goodness-of-fit check across every cell of a (years, time_steps, ...) array.

    The cell-axis counterpart of ``_check_goodness_of_fit_pearson``: one D statistic
    per (time step, cell) is evaluated with NumPy operations, so the check costs no
    Python call per cell; only candidates at the critical value defer to SciPy for an
    exact p-value.

    :param calibration_values: Calibration data with shape (years, time_steps, ...)
    :param probabilities_of_zero: Probability of zero, shaped (time_steps, ...)
    :param locs: Location parameters, shaped (time_steps, ...)
    :param scales: Scale parameters, shaped (time_steps, ...)
    :param skews: Skewness parameters, shaped (time_steps, ...)
    """
    num_years = calibration_values.shape[0]
    time_steps = calibration_values.shape[1]
    cell_count = int(np.prod(calibration_values.shape[2:], dtype=np.intp))

    # the per-series check drops zero values as well as NaNs before ranking, so both
    # are replaced with +inf to let each cell's valid sample lead along the year axis
    valid_mask = ~np.isnan(calibration_values) & (calibration_values != 0)
    sorted_values = np.sort(np.where(valid_mask, calibration_values, np.inf), axis=0)
    valid_counts = np.count_nonzero(valid_mask, axis=0)

    # fit failures are marked by all-zero parameters, and the per-series check skips
    # cells whose parameters are invalid or whose scale is not positive
    parameters_valid = ~((locs == 0) & (scales == 0) & (skews == 0))
    parameters_valid &= np.isfinite(locs) & np.isfinite(scales) & np.isfinite(skews) & (scales > 0)
    parameters_valid &= valid_counts > 0

    ranks = np.arange(1, num_years + 1).reshape((-1,) + (1,) * (calibration_values.ndim - 1))
    valid_positions = (ranks <= valid_counts) & parameters_valid[np.newaxis]
    with np.errstate(divide="ignore", invalid="ignore"):
        cdf_values = scipy.stats.pearson3.cdf(
            np.asarray(sorted_values, dtype=float),
            np.asarray(skews, dtype=float)[np.newaxis],
            loc=np.asarray(locs, dtype=float)[np.newaxis],
            scale=np.asarray(scales, dtype=float)[np.newaxis],
        )
    critical_tolerance = 0.0
    if np.issubdtype(calibration_values.dtype, np.floating):
        critical_tolerance = float(np.finfo(calibration_values.dtype).eps)
    poor_fits = _spatial_poor_fits(
        sorted_values,
        valid_counts,
        valid_positions,
        cdf_values,
        critical_tolerance,
        lambda column, candidate: cdf_values[(slice(0, column.size),) + candidate],
    )

    _warn_poor_fit(poor_fits, Distribution.pearson, time_steps * cell_count, spatial=True)


def _replace_zeros_with_nan(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Create a copy of values with zeros replaced by NaN.

    This helper centralizes the zero-to-NaN conversion logic used when fitting
    gamma distributions, where zeros must be excluded from the fitting process
    but their positions need to be tracked for later probability calculations.

    :param values: Input array potentially containing zeros
    :return: Tuple of (zero_mask, values_copy) where:
        - zero_mask: Boolean array where True indicates original zero positions
        - values_copy: Copy of input with zeros replaced by NaN
    """
    values_copy = values.copy()
    zero_mask = values == 0
    values_copy[zero_mask] = np.nan
    return zero_mask, values_copy


def _native_float64(*arrays: np.ndarray) -> bool:
    """Whether compute's switch is on and the extension takes every operand without changing reporting."""
    return _native is not None and _native_backend.takes(*arrays)


def _as_columns(values: np.ndarray) -> np.ndarray:
    """View a (years, periods, ``*cells``) block as the (years, columns) the Rust kernels take."""
    return values.reshape(values.shape[0], math.prod(values.shape[1:]))


def _per_column(parameter: np.ndarray, values: np.ndarray) -> np.ndarray | None:
    """A float64 fit parameter as one value per (period, cell) column of ``values``.

    None when the parameter is not a plain aligned float64 ``ndarray``, varies along
    the year axis, or does not broadcast to the columns, which only a caller-supplied
    parameter can do; Python handles those. A masked array or ``DataArray`` is not
    plain: the NumPy path reads its mask or labels, which a bare buffer would drop.
    """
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


def _native_gamma_parameters(calibration_values: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The Rust Thom (1958) closed-form gamma fit, shaped like the NumPy block it mirrors, or None.

    np.nanmean emits an empty-slice warning even when floating-point errors are
    ignored, so when fit warnings are enabled a column with no positive value
    keeps the Python reductions. The warning-free bootstrap can use Rust for
    those columns too, so empty columns cannot change how neighbours are fitted.
    """
    if not _native_float64(calibration_values):
        return None
    if _FIT_WARNINGS_ENABLED.get() and not np.all(np.any(calibration_values > 0.0, axis=0)):
        return None
    native = _native_backend.kernels(_native, "gamma_parameters")
    if native is None:
        return None
    alphas, betas = native.gamma_parameters(_as_columns(calibration_values))
    step_shape = calibration_values.shape[1:]
    return alphas.reshape(step_shape), betas.reshape(step_shape)


def _native_gamma_probabilities(
    values: np.ndarray, alphas: np.ndarray, betas: np.ndarray, probabilities_of_zero: np.ndarray
) -> np.ndarray | None:
    """The Rust zero-inflated gamma CDF, or None where the Python implementation runs."""
    if not _native_float64(values):
        return None
    alpha_columns = _per_column(alphas, values)
    beta_columns = _per_column(betas, values)
    zero_columns = _per_column(probabilities_of_zero, values)
    if alpha_columns is None or beta_columns is None or zero_columns is None:
        return None
    native = _native_backend.kernels(_native, "gamma_probabilities")
    if native is None:
        return None
    probabilities: np.ndarray = native.gamma_probabilities(
        _as_columns(values), alpha_columns, beta_columns, zero_columns
    )
    return probabilities.reshape(values.shape)


def _native_pnp_percentages(
    scale_sums: np.ndarray, calibration_sums: np.ndarray, period_length: int
) -> np.ndarray | None:
    """The Rust PNP normals and their ratios, or None where the Python implementation runs."""
    if not _native_float64(scale_sums, calibration_sums):
        return None
    native = _native_backend.kernels(_native, "pnp_normals", "pnp_percentages")
    if native is None:
        return None
    period_sums = _as_columns(calibration_sums)
    normals = native.pnp_normals(period_sums).reshape(period_length, -1)
    percentages: np.ndarray = native.pnp_percentages(_as_columns(scale_sums), normals)
    return percentages.reshape(scale_sums.shape)


def _native_pci(rainfall_mm: np.ndarray) -> np.ndarray | None:
    """The Rust PCI as the one-element array the Python implementation returns, or None.

    A masked, non-float64, or non-1-D input keeps the Python implementation, which owns
    the missing-value and year-length validation that precedes it.
    """
    if rainfall_mm.ndim != 1 or not _native_float64(rainfall_mm):
        return None
    native = _native_backend.kernels(_native, "pci")
    if native is None:
        return None
    return np.array([native.pci(rainfall_mm)])


# The L-moment fits take a block only when every value is NaN or small enough that the
# weighted sums cannot overflow. An infinity or an overflow makes the L-moments NaN, which
# the single-series Python fit passes through as NaN parameters but the cell-axis fit (and
# the Rust fit) mark invalid, so those blocks keep the Python fit.
_NATIVE_LMOMENT_BOUND = 1e100


def _native_lmoment_input(calibration_values: np.ndarray) -> bool:
    """Whether the Rust L-moment fits take ``calibration_values`` and match the Python fit."""
    # NaN compares False both ways, so only a value past the bound (or an infinity) fails
    return _native_float64(calibration_values) and not (
        (calibration_values > _NATIVE_LMOMENT_BOUND).any() or (calibration_values < -_NATIVE_LMOMENT_BOUND).any()
    )


def _native_pearson_parameters(
    calibration_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int] | None:
    """The Rust Pearson Type III fit, shaped like the NumPy block it mirrors, or None.

    :return: probability of zero, loc, scale, and skew shaped (time_steps, ``*cells``),
        and the count of (time step, cell) fits that failed; None where the Python
        fit runs
    """
    if not _native_lmoment_input(calibration_values):
        return None
    native = _native_backend.kernels(_native, "pearson_parameters")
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


def _native_pearson_cdf(values: np.ndarray, skew: np.ndarray, loc: np.ndarray, scale: np.ndarray) -> np.ndarray | None:
    """The Rust ``scipy.stats.pearson3.cdf``, or None where the Python implementation runs."""
    if values.ndim < 2 or not _native_float64(values):
        return None
    skew_columns = _per_column(skew, values)
    loc_columns = _per_column(loc, values)
    scale_columns = _per_column(scale, values)
    if skew_columns is None or loc_columns is None or scale_columns is None:
        return None
    native = _native_backend.kernels(_native, "pearson_cdf")
    if native is None:
        return None
    cdf: np.ndarray = native.pearson_cdf(_as_columns(values), skew_columns, loc_columns, scale_columns)
    return cdf.reshape(values.shape)


def _native_loglogistic_parameters(
    calibration_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
    """The Rust GLO fit, shaped like the NumPy block it mirrors, or None.

    :return: loc, scale, and shape shaped (time_steps, ``*cells``), and the count of
        (time step, cell) fits that failed; None where the Python fit runs
    """
    if not _native_lmoment_input(calibration_values):
        return None
    native = _native_backend.kernels(_native, "loglogistic_parameters")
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


def _native_loglogistic_cdf(
    values: np.ndarray, locs: np.ndarray, scales: np.ndarray, shapes: np.ndarray
) -> np.ndarray | None:
    """The Rust GLO CDF clipped to [0, 1], or None where the Python implementation runs."""
    if values.ndim < 2 or not _native_float64(values):
        return None
    loc_columns = _per_column(locs, values)
    scale_columns = _per_column(scales, values)
    shape_columns = _per_column(shapes, values)
    if loc_columns is None or scale_columns is None or shape_columns is None:
        return None
    native = _native_backend.kernels(_native, "loglogistic_cdf")
    if native is None:
        return None
    probabilities: np.ndarray = native.loglogistic_cdf(_as_columns(values), loc_columns, scale_columns, shape_columns)
    return probabilities.reshape(values.shape)


def _native_tukey_probabilities(climatology: np.ndarray, values: np.ndarray, pads: np.ndarray) -> np.ndarray | None:
    """The Rust rank count and Tukey plotting position, or None where the Python implementation runs."""
    if not _native_float64(climatology, values):
        return None
    native = _native_backend.kernels(_native, "tukey_probabilities")
    if native is None:
        return None
    # the per-column pad counts arrive as NumPy integers; the kernel takes float64
    probabilities: np.ndarray = native.tukey_probabilities(climatology, values, np.asarray(pads, dtype=np.float64))
    return probabilities


def _native_hastings_inverse_normal(probabilities: np.ndarray) -> np.ndarray | None:
    """The Rust Hastings inverse normal, or None where the Python implementation runs."""
    if not _native_float64(probabilities):
        return None
    native = _native_backend.kernels(_native, "hastings_inverse_normal")
    if native is None:
        return None
    normal: np.ndarray = native.hastings_inverse_normal(probabilities)
    return normal


def _nanmean_axis0(values: np.ndarray) -> np.ndarray:
    """``np.nanmean(values, axis=0)``, which warns "Mean of empty slice" for a column with no value.

    The warning is the gamma fit's documented outcome for such a column (the native-parity tests pin it), so it
    stays. Inside :func:`_fit_warnings_suppressed`, where a bootstrap refits simulated samples, it describes no real
    series, and the only other way to silence it, ``warnings.catch_warnings()``, mutates process-global filter state
    that a concurrent spatial block could lose or leak (see the percentage-of-normal note in ``drought/indices.py``).
    There an explicit count and sum give the same values, and NaN for an empty column, with no warning.
    """
    if _FIT_WARNINGS_ENABLED.get():
        return cast("np.ndarray", np.nanmean(values, axis=0))
    # A contiguous year axis keeps the summation order independent of the batch shape.
    columns = np.ascontiguousarray(np.moveaxis(values, 0, -1))
    counts = np.count_nonzero(~np.isnan(columns), axis=-1)
    return np.where(counts > 0, np.nansum(columns, axis=-1) / np.maximum(counts, 1), np.nan)


def gamma_parameters(
    values: np.ndarray,
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes the gamma distribution parameters alpha and beta.

    The fit is Thom's (1958) closed-form approximation to the maximum-likelihood estimate
    (Monthly Weather Review 86(4), 117-122), not full maximum likelihood and not the
    method of moments.

    :param values: 2-D array of values, with each row typically representing a year
                   containing twelve columns representing the respective calendar
                   months, or 366 days per column as if all years were leap years
    :param data_start_year: the initial year of the input values array
    :param calibration_start_year: the initial year to use for the calibration period
    :param calibration_end_year: the final year to use for the calibration period
    :param periodicity: the type of time series represented by the input data,
        valid values are 'monthly' or 'daily'
        'monthly': array of monthly values, assumed to span full years,
        i.e. the first value corresponds to January of the initial year and any
        missing final months of the final year filled with NaN values, with
        size == # of years * 12
        'daily': array of full years of daily values with 366 days per year,
        as if each year were a leap year and any missing final months of the final
        year filled with NaN values, with array size == (# years * 366)
    :return: two 2-D arrays of gamma fitting parameter values, corresponding in size
        and shape of the input array
    :rtype: tuple of two 2-D numpy.ndarrays of floats, alphas and betas
    """
    log = _fit_logger(
        operation="gamma_parameters",
        distribution="gamma",
        periodicity=str(periodicity),
        calibration_period=f"{calibration_start_year}-{calibration_end_year}",
    )
    log.info("distribution_fitting_started")

    # if we're passed all missing values then we can't compute anything,
    # then we return an array of missing values
    if (isinstance(values, np.ma.MaskedArray) and values.mask.all()) or np.all(np.isnan(values)):
        if periodicity is Periodicity.monthly:
            shape = (12,)
        elif periodicity is Periodicity.daily:
            shape = (366,)
        else:
            raise PeriodicityError(f"Unsupported periodicity: {periodicity}", periodicity_value=str(periodicity))
        if values.ndim > 2:
            # validated spatial arrays carry the periods along axis 1: (periods, *cells)
            shape = values.shape[1:]
        alphas = np.full(shape=shape, fill_value=np.nan)
        betas = np.full(shape=shape, fill_value=np.nan)
        return alphas, betas

    # validate (and possibly reshape) the input array
    values = _validate_array(values, periodicity)

    # save reference to original values before zero replacement for data quality checks
    original_values = values

    # replace zeros with NaNs (zeros are excluded from gamma fitting)
    _, values = _replace_zeros_with_nan(values)

    # use the full period of record when the record does not cover the calibration period
    period = resolve_calibration_period(
        data_start_year, values.shape[0], calibration_start_year, calibration_end_year, policy="clamp"
    )

    # get the values for the current calendar time step
    # that fall within the calibration years period
    calibration_values = values[period.rows, :]
    original_calibration = original_values[period.rows, :]

    # check calibration data quality and emit warnings if needed
    _check_calibration_data_quality(
        original_calibration, period.start_year, period.end_year, (calibration_start_year, calibration_end_year)
    )
    log = log.bind(calibration_period=f"{period.start_year}-{period.end_year}")

    # compute the gamma distribution's shape and scale parameters, alpha and beta
    # using Thom's (1958) closed-form approximation to the maximum-likelihood estimate
    native_fit = _native_gamma_parameters(calibration_values)
    if native_fit is not None:
        alphas, betas = native_fit
    else:
        means = _nanmean_axis0(calibration_values)
        log_means = np.log(means)
        logs = np.log(calibration_values)
        mean_logs = _nanmean_axis0(logs)
        a = log_means - mean_logs
        alphas = (1 + np.sqrt(1 + 4 * a / 3)) / (4 * a)
        betas = means / alphas

    # check goodness-of-fit and emit warning if poor
    _check_goodness_of_fit_gamma(calibration_values, alphas, betas)

    log.info("distribution_fitting_completed", output_shape=str(alphas.shape))
    return alphas, betas


def _validate_beta_support(values: np.ndarray) -> None:
    """
    Reject a value outside the beta distribution's [0, 1] support.

    A bounded series stays bounded through the mean aggregation ADR-0019 pairs with
    this family, but floating-point rounding can land a windowed mean a few ulps
    outside the range, which ``_BETA_SUPPORT_TOLERANCE`` absorbs. A real excursion is a
    data error the caller must resolve: clipping it would standardize a different
    series, the reason the parametric families reject a signed series rather than clip
    it (ADR-0019, decision 3).

    :param values: the validated values
    :raises InvalidArgumentError: if a value lies outside the tolerated support
    """
    valid_mask = ~np.isnan(values)
    if not np.any(valid_mask):
        return
    minimum = float(np.min(values[valid_mask]))
    maximum = float(np.max(values[valid_mask]))
    if minimum < -_BETA_SUPPORT_TOLERANCE or maximum > 1.0 + _BETA_SUPPORT_TOLERANCE:
        raise InvalidArgumentError(
            "The beta distribution supports only values in [0, 1], and these span "
            f"[{minimum!r}, {maximum!r}]; use aggregation='mean' so a window stays in the range, "
            "or rescale the series into the support.",
            argument_name="values",
            argument_value=f"[{minimum!r}, {maximum!r}]",
            valid_values="[0, 1]",
        )


def beta_parameters(
    values: np.ndarray,
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the beta distribution's shape parameters and its two boundary masses.

    The shape parameters come from the method of moments over each calendar step's
    interior calibration values, those strictly between 0 and 1: an exact 0 or 1 is a
    boundary point mass, not an observation of the interior shape, exactly as a zero
    is excluded from a gamma fit. A step needs at least two interior values for the
    sample variance the method needs, and a step without them reports NaN parameters.

    The boundary masses are the fraction of each step's non-missing calibration values
    equal to 0 and to 1, so a step without calibration data reports NaN masses.

    No independent implementation of this estimator is available to check against (the
    R ``SEI`` package has no beta fit), so the evidence for this fit is specification
    and regression only; see ADR-0024.

    :param values: 2-D array of values within [0, 1], with each row typically
                   representing a year containing twelve columns representing the
                   respective calendar months, or 366 days per column as if all years
                   were leap years
    :param data_start_year: the initial year of the input values array
    :param calibration_start_year: the initial year to use for the calibration period
    :param calibration_end_year: the final year to use for the calibration period
    :param periodicity: the type of time series represented by the input data,
        either monthly (12 time steps per year) or daily (366 time steps per year)
    :return: four 1-D or 2-D arrays of fitting parameter values, shaped
        (time_steps,) for a single series or (time_steps, ``*cells``) for a spatial
        block: the two shape parameters, the probability of zero, and the
        probability of one
    :raises InvalidArgumentError: if a value lies outside [0, 1] beyond the rounding
        tolerance of a windowed mean
    """
    log = _logger.bind(
        operation="beta_parameters",
        distribution="beta",
        periodicity=str(periodicity),
        calibration_period=f"{calibration_start_year}-{calibration_end_year}",
    )
    log.info("distribution_fitting_started")

    # if we're passed all missing values then we can't compute anything,
    # then we return arrays of missing values
    if (isinstance(values, np.ma.MaskedArray) and values.mask.all()) or np.all(np.isnan(values)):
        if periodicity is Periodicity.monthly:
            shape: tuple[int, ...] = (12,)
        elif periodicity is Periodicity.daily:
            shape = (366,)
        else:
            raise PeriodicityError(f"Unsupported periodicity: {periodicity}", periodicity_value=str(periodicity))
        if values.ndim > 2:
            # validated spatial arrays carry the periods along axis 1: (periods, *cells)
            shape = values.shape[1:]
        missing = np.full(shape=shape, fill_value=np.nan)
        return missing, missing.copy(), missing.copy(), missing.copy()

    # a mask is a missing marker, so make it the explicit NaN the reductions read
    if np.ma.isMaskedArray(values):
        values = np.ma.filled(values.astype(float), np.nan)

    # validate (and possibly reshape) the input array
    values = _validate_array(values, periodicity)
    _validate_beta_support(values)

    # use the full period of record when the record does not cover the calibration period
    period = resolve_calibration_period(
        data_start_year, values.shape[0], calibration_start_year, calibration_end_year, policy="clamp"
    )

    # get the values for the current calendar time step
    # that fall within the calibration years period
    calibration_values = values[period.rows, :]

    # check calibration data quality and emit warnings if needed
    _check_calibration_data_quality(
        calibration_values, period.start_year, period.end_year, (calibration_start_year, calibration_end_year)
    )
    log = log.bind(calibration_period=f"{period.start_year}-{period.end_year}")

    probabilities_of_zero = _calibration_probability_of(calibration_values, 0.0)
    probabilities_of_one = _calibration_probability_of(calibration_values, 1.0)

    # the masses count the exact boundary values, so only the strict interior carries the
    # shape parameters: a value a few ulps inside a boundary is an interior observation
    # and is standardized through the fitted CDF, not placed with the boundary mass
    interior = np.where((calibration_values > 0.0) & (calibration_values < 1.0), calibration_values, np.nan)
    # an interior column with fewer than two values has no sample variance, and it is
    # reduced with explicit counts rather than np.nanmean/np.nanvar: those warn on an
    # empty slice, and the only way to silence the warning is warnings.catch_warnings(),
    # which mutates process-global filter state and so cannot be used where concurrent
    # spatial blocks may be inside the reduction (see the percentage_of_normal note in
    # indices.py). A column with no value has a zero mean and a NaN variance, which the
    # validity mask below discards.
    interior_valid = ~np.isnan(interior)
    interior_counts = np.count_nonzero(interior_valid, axis=0)
    means = np.nansum(interior, axis=0) / np.maximum(interior_counts, 1)
    deviations = np.where(interior_valid, interior, means) - means
    sum_of_squares = np.sum(deviations * deviations, axis=0)
    variances = np.where(interior_counts > 1, sum_of_squares / np.maximum(interior_counts - 1, 1), np.nan)

    # method of moments: the two shapes from the interior mean and sample variance
    with np.errstate(divide="ignore", invalid="ignore"):
        common = means * (1.0 - means) / variances - 1.0
        alphas = means * common
        betas = (1.0 - means) * common

    valid = np.isfinite(alphas) & np.isfinite(betas) & (alphas > 0.0) & (betas > 0.0)
    alphas = np.where(valid, alphas, np.nan)
    betas = np.where(valid, betas, np.nan)

    log.info("distribution_fitting_completed", output_shape=str(alphas.shape))
    return alphas, betas, probabilities_of_zero, probabilities_of_one


def prepare_input_shape(values: np.ndarray, spatial_time_major: bool) -> np.ndarray:
    """
    Flatten a 2-D input, pass a declared time-major spatial block through unchanged,
    and reject any other shape.

    We expect to operate upon a 1-D array, so a 2-D array is flattened. A time-major
    spatial block keeps its trailing cell dims, so that the scaling and everything
    downstream runs once per cell set rather than per cell, but only when the caller
    says the block is time-major: reading it by default would silently re-read a
    (years, periods, ``*cells``) array along the wrong axis.
    """
    shape = values.shape
    if len(shape) == 2:
        return values.flatten()
    if len(shape) > 2:
        # every array with three or more dimensions is read as a time-major block, except
        # when its first cell axis is a calendar period length: that shape is equally
        # readable as a (years, periods, *cells) array, so it must be declared
        if not spatial_time_major and shape[1] in _PERIOD_LENGTHS:
            _logger.error(
                "validation_error",
                operation="prepare_scaled",
                reason="ambiguous_spatial_shape",
                shape=str(shape),
            )
            raise ValueError(
                f"Invalid shape of input array: {shape} -- a (time, *cells) block whose first cell axis "
                "is a calendar period length is ambiguous with a (years, periods, *cells) array; "
                "declare it with spatial_time_major=True"
            )
        return values
    if len(shape) != 1:
        _logger.error(
            "validation_error",
            operation="prepare_scaled",
            reason="invalid_shape",
            shape=str(shape),
        )
        raise ValueError(
            f"Invalid shape of input array: {shape} -- only 1-D arrays, 2-D (years, periods) "
            "arrays, and declared time-major spatial blocks are supported"
        )
    return values


def _sum_in_time_order(values: np.ndarray, scale: int) -> np.ndarray:
    """Sum each complete window in time order, independently of the array layout."""
    result = np.full(values.shape, np.nan)
    sums = result[scale - 1 :]
    size = sums.shape[0]
    sums[...] = values[:size]
    for offset in range(1, scale):
        sums += values[offset : offset + size]
    return result


def prepare_scaled(
    values: np.ndarray,  # NOSONAR (S107) preserves the shared preparation options and lets bootstrap fix the sum order.
    scale: int,
    periodicity: Periodicity,
    *,
    clip_negatives: bool = True,
    reshape: bool = True,
    spatial_time_major: bool = False,
    aggregation: Aggregation = "sum",
    _fixed_sum_order: bool = False,
) -> np.ndarray:
    """
    Prepare an array of values for distribution fitting by flattening, clipping,
    combining each time step over the specified scale (summing it, or averaging it
    with ``aggregation="mean"``), and reshaping.

    This is the single owner of the preparation pipeline shared by the fitting-based
    indices (SPI, SPEI, EDDI, PNP) and the specialized CLI, so a policy change lands
    in every index at once. An all-missing 1-D or 2-D input is returned as a flattened
    array without computing anything, which callers can detect with
    ``prepared.ndim == 1`` in order to short-circuit; an all-missing time-major spatial
    input is returned with its (time, ``*cells``) shape. Shape errors are raised as
    ``ValueError``, the convention established by ``_validate_array`` and
    ``utils.reshape_to_2d``; an invalid periodicity raises ``PeriodicityError``, and a
    scale longer than the series raises ``InsufficientDataError``.

    Args:
        values: The array of values, either 1-D, 2-D (years, periods), or a time-major
            spatial array with shape (time, ``*cells``) and three or more dimensions,
            whose trailing cell dimensions are preserved.
        scale: The number of values for which each sliding summation will encompass.
        periodicity: Specifies whether data is monthly (12 time steps per year), daily
            (366), or hourly (8784).
        clip_negatives: Whether negative values are clipped to zero, defaults to True.
        reshape: Whether the scaled values are reshaped to (years, period_length),
            defaults to True. For a time-major spatial input the result is
            (years, period_length, ``*cells``). ``indices.percentage_of_normal`` passes
            False, since it averages the un-reshaped 1-D sums over each calendar period.
        spatial_time_major: Declares that a three-or-more-dimensional ``values`` is a
            time-major block of independent time series, shaped (time, ``*cells``). That is
            how a block is read anyway, except when the first cell axis is a calendar
            period length (12, 366, or 8784), which makes the shape equally readable as
            a (years, periods, ``*cells``) array; there the caller has to say which it means.
            ``xarray_adapter`` sets this for every block it packs.
        aggregation: Whether each window is summed ("sum", the SPI/SPEI accumulation and
            the default) or averaged ("mean") over ``scale``. A mean is the window sum
            divided by ``scale``, so the leading (scale - 1) pad and any window holding a
            missing value stay NaN exactly as they do for a sum; a ``scale`` of 1 is the
            identity under either operation.
        _fixed_sum_order: Use the same summation order in every layout when the
            bootstrap needs identical input bytes for its random streams.

    Returns:
        The scaled values, either 2-D with shape (years, periodicity.period_length),
        three or more dimensions with shape (years, periodicity.period_length, ``*cells``)
        for a time-major spatial input, or 1-D when an all-missing input or
        ``reshape=False``.
    """
    _logger.debug("scaling_started", operation="prepare_scaled", scale=scale, periodicity=str(periodicity))

    # periodicity must be validated regardless of whether the result is reshaped,
    # since reshape_values() is the only other place this is checked and it's
    # skipped entirely when reshape=False
    if not isinstance(periodicity, Periodicity):
        raise PeriodicityError(f"Invalid periodicity argument: {periodicity}", periodicity_value=str(periodicity))
    _validate_aggregation(aggregation)

    values = prepare_input_shape(values, spatial_time_major)

    # a scale longer than the series cannot produce a single complete sum, and
    # np.convolve's "valid" mode would silently return a longer result than the
    # input; the xarray adapter pre-checks its adapted length, so this is the NumPy
    # path's equivalent and both paths fail with the same error. This check precedes
    # the all-missing return so that a short all-missing series fails loudly too.
    available_steps = values.shape[0]
    if scale > available_steps:
        raise InsufficientDataError(
            f"Insufficient data for scale={scale}: {available_steps} time steps available, "
            f"but at least {scale} required.",
            non_zero_count=available_steps,
            required_count=scale,
        )

    # if we're passed all missing values then we can't compute anything,
    # so we return the same array of missing values
    if is_all_missing(values):
        return values

    # a partially masked input must become explicit NaN before sum_to_scale, since its
    # spatial branch concatenates through np.concatenate, which drops the mask and lets
    # the underlying fill values leak into sliding sums, calibration normals, and
    # percentages.
    if np.ma.isMaskedArray(values):
        values = np.ma.filled(values.astype(float), np.nan)

    # clip any negative values to zero. np.any(values < 0.0) is NaN-safe (NaN < 0
    # is False) and mask-safe (MaskedArray.any() ignores masked entries), unlike
    # np.amin/np.nanmin which either miss negatives behind a NaN or reach under a mask.
    if clip_negatives and bool(np.any(values < 0.0)):
        _logger.warning("negative_values_clipped", operation="prepare_scaled")
        values = np.clip(values, a_min=0.0, a_max=None)

    # get a sliding sums array, with each time step's value scaled
    # by the specified number of time steps
    scaled_values = _sum_in_time_order(values, scale) if _fixed_sum_order and scale > 1 else sum_to_scale(values, scale)

    # a masked sum stands for the missing value it represents, so make it an explicit NaN
    if np.ma.isMaskedArray(scaled_values):
        scaled_values = np.ma.filled(scaled_values.astype(float), np.nan)

    # a mean is the windowed sum over the window's own length, so the NaN pad and any
    # window holding a missing value carry through unchanged; scale 1 needs no divide
    if aggregation == "mean" and scale > 1:
        scaled_values /= scale

    # reshape precipitation values to (years, 12) for monthly,
    # or to (years, 366) for daily
    if reshape:
        scaled_values = (
            reshape_time_major(scaled_values, periodicity)
            if scaled_values.ndim > 2
            else reshape_values(scaled_values, periodicity)
        )

    _logger.debug("scaling_completed", operation="prepare_scaled", output_shape=str(scaled_values.shape))
    return scaled_values


def _missing_where_zero_mass_undefined(
    transformed: np.ndarray, placement_mask: np.ndarray, undefined_zero_mass: np.ndarray
) -> np.ndarray:
    """Make the zeros of a step with no defined zero mass NaN (ADR-0015, decision 4)."""
    if not np.any(undefined_zero_mass):
        return transformed
    marked: np.ndarray = np.where(placement_mask & undefined_zero_mass, np.nan, transformed)
    return marked


def transform_fitted_gamma(
    values: np.ndarray,
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
    alphas: np.ndarray | None = None,
    betas: np.ndarray | None = None,
    probabilities_of_zero: np.ndarray | None = None,
    output_scale: OutputScale = "normal",
    *,
    zero_handling: ZeroHandling = "classic",
) -> np.ndarray:
    """
    Fit values to a gamma distribution and transform the values to corresponding
    normalized sigmas.

    :param values: 2-D array of values, with each row typically representing a year
                   containing twelve columns representing the respective calendar
                   months, or 366 days per column as if all years were leap years
    :param data_start_year: the initial year of the input values array
    :param calibration_start_year: the initial year to use for the calibration period
    :param calibration_end_year: the final year to use for the calibration period
    :param periodicity: the type of time series represented by the input data,
        valid values are 'monthly' or 'daily'
        'monthly': array of monthly values, assumed to span full years,
        i.e. the first value corresponds to January of the initial year and any
        missing final months of the final year filled with NaN values, with
        size == # of years * 12
        'daily': array of full years of daily values with 366 days per year,
        as if each year were a leap year and any missing final months of the final
        year filled with NaN values, with array size == (# years * 366)
    :param alphas: pre-computed gamma fitting parameters
    :param betas: pre-computed gamma fitting parameters
    :param probabilities_of_zero: pre-computed probability of zero for each month or
        day of the year, in [0, 1], shaped like ``alphas``; when omitted it is the
        zero fraction of each step's non-missing calibration-period values,
        matching ``pearson_parameters`` (ADR-0015, decision 4). A step whose
        probability of zero is 1 is treated as having none, as no gamma
        distribution can be fitted to it. A step with no calibration data, or a
        NaN supplied here, has no defined zero mass, and its zeros are NaN.
    :param output_scale: one of ``compute.OUTPUT_SCALES``; "probability" returns the
        fitted cumulative probability, "bounded" returns ``2p - 1``, and "normal"
        (the default) returns the standard-normal z-score
    :param zero_handling: where a zero is placed within the zero mass:
        ``"classic"`` (the default, and the existing behavior) scores it
        ``Φ⁻¹(p0)``, ``"center_of_mass"`` ``Φ⁻¹(p0 / 2)``, and ``"mean_zero"``
        ``−φ(Φ⁻¹(p0)) / p0``. Only steps whose effective ``p0``, after the resets
        above, satisfies ``0 < p0 < 1`` are moved. On the probability and bounded
        scales both non-classic modes place it at ``p0 / 2``. The values are
        expected to be non-negative, as the index functions clip them; a negative
        value is placed with the zeros. See ADR-0015.
    :return: 2-D array of transformed/fitted values, corresponding in size
        and shape of the input array
    :rtype: numpy.ndarray of floats
    :raises ValueError: if ``zero_handling`` is not one of the three modes, a
        supplied ``alphas`` or ``betas`` does not broadcast to the values, a
        supplied ``probabilities_of_zero`` has cell dimensions that do not match
        the values, or a supplied ``probabilities_of_zero`` has a value outside
        [0, 1]
    """
    return _transform_fitted(
        values,
        Distribution.gamma,
        data_start_year,
        calibration_start_year,
        calibration_end_year,
        periodicity,
        {"alpha": alphas, "beta": betas, "prob_zero": probabilities_of_zero},
        output_scale,
        zero_handling,
    )


def _gamma_fit(
    values: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
    probabilities_of_zero: np.ndarray,
    output_scale: OutputScale,
    zero_handling: ZeroHandling,
) -> np.ndarray:
    """Apply the gamma CDF, zero mass, and requested output scale."""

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
    probabilities = _native_gamma_probabilities(values, alphas, betas, probabilities_of_zero)
    if probabilities is None:
        # Replace zeros with NaNs for the CDF (zeros are excluded from the gamma fit)
        # and get mask of zero positions for later probability calculations
        zero_mask, values_for_fitting = _replace_zeros_with_nan(values)

        # find the gamma probability values using the gamma CDF
        try:
            gamma_probabilities = scipy.stats.gamma.cdf(values_for_fitting, a=alphas, scale=betas)
        except (ValueError, RuntimeError, FloatingPointError) as e:
            raise DistributionFittingError(
                f"Gamma distribution CDF computation failed: {e}",
                distribution_name="gamma",
                input_shape=values_for_fitting.shape,
                parameters={
                    "alphas": _summarize_array(alphas, "alphas"),
                    "betas": _summarize_array(betas, "betas"),
                    "values": _summarize_array(values_for_fitting, "values"),
                },
                suggestion="Try using pearson3 distribution instead",
                underlying_error=e,
            ) from e

        # where the input values were zero the CDF will have returned NaN, but since
        # we're treating zeros as a separate probability mass we should treat the
        # gamma probability for zeros as 0.0
        gamma_probabilities[zero_mask] = 0.0

        # TODO explain this better
        # (normalize including the probability of zero, putting into the range [0..1]?)
        probabilities = probabilities_of_zero + ((1 - probabilities_of_zero) * gamma_probabilities)

    # a negative value is below every zero, so it is placed with them
    placement_mask = values <= 0.0

    # on the probability and bounded scales the fitted cumulative probability is
    # the result, so the inverse-normal transform is skipped
    scaled = _map_non_normal_scale(probabilities, output_scale)
    if scaled is not None:
        scaled = _place_zeros(scaled, placement_mask, probabilities_of_zero, zero_handling, output_scale)
        scaled = _missing_where_zero_mass_undefined(scaled, placement_mask, undefined_zero_mass)
        return scaled

    # the values we'll return are the values at which the probabilities of
    # a normal distribution are less than or equal to the computed probabilities,
    # as determined by the normal distribution's quantile (or inverse
    # cumulative distribution) function
    result_values: np.ndarray
    native = _native_backend.kernels(_native, "norm_ppf") if _native_float64(probabilities) else None
    if native is not None:
        result_values = native.norm_ppf(probabilities)
    else:
        try:
            result_values = scipy.stats.norm.ppf(probabilities)
        except (ValueError, RuntimeError, FloatingPointError) as e:
            raise DistributionFittingError(
                f"Normal distribution inverse CDF (ppf) computation failed during gamma transformation: {e}",
                distribution_name="gamma",
                input_shape=probabilities.shape,
                parameters={
                    "probabilities": _summarize_array(probabilities, "probabilities"),
                    "alphas": _summarize_array(alphas, "alphas"),
                    "betas": _summarize_array(betas, "betas"),
                },
                suggestion="Try using pearson3 distribution instead",
                underlying_error=e,
            ) from e

    result_values = _place_zeros(result_values, placement_mask, probabilities_of_zero, zero_handling)
    result_values = _missing_where_zero_mass_undefined(result_values, placement_mask, undefined_zero_mass)
    return result_values


def transform_fitted_beta(
    values: np.ndarray,
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
    alphas: np.ndarray | None = None,
    betas: np.ndarray | None = None,
    probabilities_of_zero: np.ndarray | None = None,
    probabilities_of_one: np.ndarray | None = None,
    output_scale: OutputScale = "normal",
    *,
    zero_handling: ZeroHandling = "classic",
) -> np.ndarray:
    """
    Fit values to a beta distribution and transform the values to corresponding
    normalized sigmas.

    The fitted distribution is the interior one: an exact 0 or 1 is a boundary point
    mass rather than an interior observation, and the transform maps a value to
    ``p0 + (1 − p0 − p1)·F(x)``, where ``p0`` and ``p1`` are the two masses and ``F``
    is the fitted beta CDF over the open interval. A boundary value never needs the
    shape parameters, so it always scores from its own mass. A step with fewer than two
    interior calibration values has none, and any interior value evaluated at that step
    is missing.

    :param values: 2-D array of values within [0, 1], with each row typically
                   representing a year containing twelve columns representing the
                   respective calendar months, or 366 days per column as if all years
                   were leap years
    :param data_start_year: the initial year of the input values array
    :param calibration_start_year: the initial year to use for the calibration period
    :param calibration_end_year: the final year to use for the calibration period
    :param periodicity: the type of time series represented by the input data,
        either monthly (12 time steps per year) or daily (366 time steps per year)
    :param alphas: pre-computed beta shape parameters
    :param betas: pre-computed beta shape parameters
    :param probabilities_of_zero: pre-computed probability mass at 0 for each month or
        day of the year, in [0, 1], shaped like ``alphas``; when omitted it is the
        zero fraction of each step's non-missing calibration-period values. A step with
        no calibration data, or a NaN supplied here, has no defined mass at 0, and its
        zeros are NaN.
    :param probabilities_of_one: the matching probability mass at 1; the same shape,
        NaN, and omitted-value rules apply, and a step without calibration data has no
        defined mass at either boundary
    :param output_scale: one of ``compute.OUTPUT_SCALES``; "probability" returns the
        fitted cumulative probability, "bounded" returns ``2p - 1``, and "normal"
        (the default) returns the standard-normal z-score
    :param zero_handling: where a boundary value is placed within its point mass:
        ``"classic"`` (the default) scores a zero ``Φ⁻¹(p0)`` and a one
        ``Φ⁻¹(1 − p1)``, ``"center_of_mass"`` the centre of each mass, and
        ``"mean_zero"`` the normal-scale mean of each mass. Only steps whose effective
        mass satisfies ``0 < p < 1`` are moved. ADR-0015 covers the mass at 0; the
        mass at 1 mirrors it (#1169).
    :return: 2-D array of transformed/fitted values, corresponding in size and shape
        to the input array
    :raises InvalidArgumentError: if a value lies outside [0, 1] beyond the rounding
        tolerance of a windowed mean
    :raises ValueError: if ``zero_handling`` is not one of the three modes, a supplied
        shape parameter is not finite and positive (unless NaN) or does not broadcast
        to the values, a supplied boundary mass has
        cell dimensions that do not match the values or a value outside [0, 1], or the
        resolved boundary masses sum above 1
    """
    return _transform_fitted(
        values,
        Distribution.beta,
        data_start_year,
        calibration_start_year,
        calibration_end_year,
        periodicity,
        {"alpha": alphas, "beta": betas, "prob_zero": probabilities_of_zero, "prob_one": probabilities_of_one},
        output_scale,
        zero_handling,
    )


def _beta_fit(
    values: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
    probabilities_of_zero: np.ndarray,
    probabilities_of_one: np.ndarray,
    output_scale: OutputScale,
    zero_handling: ZeroHandling,
) -> np.ndarray:
    """Apply the beta CDF, both boundary masses, and requested output scale."""

    # a step whose whole calibration mass sits at one boundary has no interior fit, and
    # reports it as the extreme end it is: gamma reads an all-zero step as the extreme
    # dry end rather than the wet one, and beta reads an all-zero step as the low end
    # and an all-one step as the high end, the same convention mirrored. A step without
    # calibration data (or a supplied NaN) has no defined mass at all: its boundary
    # values are NaN below, and its interior values transform as with no mass
    # (ADR-0015, decision 4)
    undefined_zero_mass = np.isnan(probabilities_of_zero)
    undefined_one_mass = np.isnan(probabilities_of_one)
    effective_zero = np.where((probabilities_of_zero >= 1.0) | undefined_zero_mass, 0.0, probabilities_of_zero)
    effective_one = np.where((probabilities_of_one >= 1.0) | undefined_one_mass, 0.0, probabilities_of_one)

    # the CDF is defined at both boundaries, so one call over the clipped values covers
    # the interior and the boundary positions alike
    try:
        interior_probabilities = scipy.stats.beta.cdf(np.clip(values, 0.0, 1.0), a=alphas, b=betas)
    except (ValueError, RuntimeError, FloatingPointError) as e:
        raise DistributionFittingError(
            f"Beta distribution CDF computation failed: {e}",
            distribution_name="beta",
            input_shape=values.shape,
            parameters={
                "alphas": _summarize_array(alphas, "alphas"),
                "betas": _summarize_array(betas, "betas"),
                "values": _summarize_array(values, "values"),
            },
            suggestion="Check that the series lies within [0, 1] and that the shape parameters are positive",
            underlying_error=e,
        ) from e

    # a boundary position carries its own mass, not the interior CDF there. The masks name
    # the exact boundaries and the tolerated band outside them, which an accepted value in
    # that band is the rounding of, so it is placed with that boundary's mass exactly as
    # gamma places a negative with its zeros (ADR-0024, decisions 2 and 4)
    zero_mask = values <= 0.0
    one_mask = values >= 1.0
    interior_probabilities = np.where(zero_mask, 0.0, interior_probabilities)
    interior_probabilities = np.where(one_mask, 1.0, interior_probabilities)

    probabilities = effective_zero + (1.0 - effective_zero - effective_one) * interior_probabilities

    # on the probability and bounded scales the fitted cumulative probability is
    # the result, so the inverse-normal transform is skipped
    scaled = _map_non_normal_scale(probabilities, output_scale)
    if scaled is not None:
        scaled = _place_zeros(scaled, zero_mask, effective_zero, zero_handling, output_scale)
        scaled = _place_zeros(scaled, one_mask, effective_one, zero_handling, output_scale, upper=True)
        scaled = _missing_where_zero_mass_undefined(scaled, zero_mask, undefined_zero_mass)
        scaled = _missing_where_zero_mass_undefined(scaled, one_mask, undefined_one_mass)
        return scaled

    # the values we'll return are the values at which the probabilities of
    # a normal distribution are less than or equal to the computed probabilities,
    # as determined by the normal distribution's quantile (or inverse
    # cumulative distribution) function
    result_values: np.ndarray
    native = _native_backend.kernels(_native, "norm_ppf") if _native_float64(probabilities) else None
    if native is not None:
        result_values = native.norm_ppf(probabilities)
    else:
        try:
            result_values = scipy.stats.norm.ppf(probabilities)
        except (ValueError, RuntimeError, FloatingPointError) as e:
            raise DistributionFittingError(
                f"Normal distribution inverse CDF (ppf) computation failed during beta transformation: {e}",
                distribution_name="beta",
                input_shape=probabilities.shape,
                parameters={
                    "probabilities": _summarize_array(probabilities, "probabilities"),
                    "alphas": _summarize_array(alphas, "alphas"),
                    "betas": _summarize_array(betas, "betas"),
                },
                suggestion="Check that the series lies within [0, 1] and that the shape parameters are positive",
                underlying_error=e,
            ) from e

    result_values = _place_zeros(result_values, zero_mask, effective_zero, zero_handling)
    result_values = _place_zeros(result_values, one_mask, effective_one, zero_handling, upper=True)
    result_values = _missing_where_zero_mass_undefined(result_values, zero_mask, undefined_zero_mass)
    result_values = _missing_where_zero_mass_undefined(result_values, one_mask, undefined_one_mass)
    return result_values


# |shape| below this is treated as a zero-shape (ordinary logistic) GLO fit, matching
# PELGLO's SMALL constant in the R lmom package
_LOGLOGISTIC_SHAPE_TOLERANCE = 1e-6


def loglogistic_parameters(
    values: np.ndarray,
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the generalized logistic (GLO) distribution parameters corresponding to
    an array of values.

    This is the distribution R's ``SPEI`` package fits as ``"log-Logistic"`` (ub-pwm
    L-moments), i.e. the reference distribution for SPEI. Every value participates in
    the fit, including zeros: unlike gamma and Pearson Type III there is no separate
    zero mass, because SPEI's P−PET series is offset and has no physical zero mass.

    :param values: 2-D array of values, with each row representing a year containing
        twelve columns representing the respective calendar months, or 366 days per
        column as if all years were leap years; a time-major spatial block already
        folded to (years, time_steps, ``*cells``) is also accepted, and then every
        cell is fitted in one pass.
    :param data_start_year: the initial year of the input values array
    :param calibration_start_year: the initial year to use for the calibration period
    :param calibration_end_year: the final year to use for the calibration period
    :param periodicity: monthly or daily
    :return: three arrays of fitting values for the GLO distribution, with shape
        (12,) for monthly or (366,) for daily, or (time_steps, ``*cells``) for
        spatial input: location, scale, and shape
    :rtype: tuple of three numpy.ndarrays of floats (loc, scale, shape)
    """
    log = _fit_logger(
        operation="loglogistic_parameters",
        distribution="loglogistic",
        periodicity=str(periodicity),
        calibration_period=f"{calibration_start_year}-{calibration_end_year}",
    )
    log.info("distribution_fitting_started")

    calibration_values, time_steps_per_year, period = _calibration_block(
        values, data_start_year, calibration_start_year, calibration_end_year, periodicity
    )
    log = log.bind(calibration_period=f"{period.start_year}-{period.end_year}")

    native_fit = _native_loglogistic_parameters(calibration_values)
    if native_fit is not None:
        locs, scales, shapes, failed_fitting_count = native_fit
        total_fitting_count = math.prod(calibration_values.shape[1:])
    elif calibration_values.ndim > 2:
        locs, scales, shapes, failed_fitting_count = _loglogistic_parameters_spatial(calibration_values)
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

    if _default_fallback_strategy.should_warn_high_failure_rate(failed_fitting_count, total_fitting_count):
        # not log_high_failure_rate: its text names Pearson Type III and a Gamma remedy
        log.warning(
            "high_fitting_failure_rate",
            failure_count=failed_fitting_count,
            total_count=total_fitting_count,
        )
    elif failed_fitting_count:
        # as in pearson_parameters: the Rust and cell-axis fits log no failed step
        log.warning(
            "distribution_fitting_failures",
            failure_count=failed_fitting_count,
            total_count=total_fitting_count,
        )

    log.info("distribution_fitting_completed", output_shape=str(locs.shape))
    return locs, scales, shapes


def _loglogistic_parameters_spatial(
    calibration_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Fit every (time step, cell) of a (years, time_steps, ``*cells``) block at once.

    :param calibration_values: calibration data with shape (years, time_steps, ``*cells``)
    :return: three parameter arrays shaped (time_steps, ``*cells``) and the count of
        failed (time step, cell) fits
    """
    locs, scales, shapes, valid = lmoments.fit_glo_spatial(calibration_values)
    failed_fitting_count = int(np.count_nonzero(~valid))
    return locs, scales, shapes, failed_fitting_count


def _loglogistic_fit(
    values: np.ndarray,
    locs: np.ndarray,
    scales: np.ndarray,
    shapes: np.ndarray,
    output_scale: OutputScale = "normal",
) -> np.ndarray:
    """Transform values through the fitted GLO cumulative distribution.

    This is Hosking's ``cdfglo``: with parameters (loc, scale, shape) and
    ``z = (x − loc) / scale``,

        ``F(x) = 1 / (1 + exp(−y))``, where
        ``y = z`` for ``shape = 0``, else ``y = −log(1 − shape·z) / shape``.

    A position whose parameters are missing, non-finite, non-positive in scale, or
    outside the GLO's ``|shape| < 1`` support is reported as NaN. A finite value
    beyond the fitted support follows ``cdfglo``: it maps to a probability of 0 or 1,
    whose normal-scale z is infinite and which the index layer clips to its range.

    :param values: an array of values to transform
    :param locs: location parameter, broadcastable to ``values``
    :param scales: scale parameter, broadcastable to ``values``
    :param shapes: shape parameter, broadcastable to ``values``
    :param output_scale: one of ``compute.OUTPUT_SCALES``
    :return: transformed values, shaped like the broadcast of the parameters
    """
    if np.all(np.isnan(values)):
        return values

    valid = np.isfinite(locs) & np.isfinite(scales) & np.isfinite(shapes) & (scales > 0.0) & (np.abs(shapes) < 1.0)
    probabilities = _native_loglogistic_cdf(values, locs, scales, shapes)
    if probabilities is None:
        negligible_shape = np.abs(shapes) <= _LOGLOGISTIC_SHAPE_TOLERANCE
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            z = (values - locs) / scales
            y = np.where(negligible_shape, z, -np.log(np.maximum(0.0, 1.0 - (shapes * z))) / shapes)
            probabilities = 1.0 / (1.0 + np.exp(-y))
        probabilities = np.clip(probabilities, 0.0, 1.0)

    scaled = _map_non_normal_scale(probabilities, output_scale)
    if scaled is None:
        scaled = scipy.stats.norm.ppf(probabilities)
    result: np.ndarray = np.where(valid, scaled, np.nan)
    return result


def transform_fitted_loglogistic(
    values: np.ndarray,
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
    locs: np.ndarray | None = None,
    scales: np.ndarray | None = None,
    shapes: np.ndarray | None = None,
    output_scale: OutputScale = "normal",
) -> np.ndarray:
    """
    Fit values to a generalized logistic (GLO) distribution and transform the values
    to corresponding normalized sigmas.

    :param values: 2-D array of values, with each row representing a year containing
        twelve columns representing the respective calendar months, or 366 columns
        representing days as if all years were leap years. A time-major spatial block
        already folded to (years, time_steps, ``*cells``) is also accepted.
    :param data_start_year: the initial year of the input values array
    :param calibration_start_year: the initial year to use for the calibration period
    :param calibration_end_year: the final year to use for the calibration period
    :param periodicity: the periodicity of the time series represented by the input data
    :param locs: pre-computed GLO location parameters, one per calendar step
    :param scales: pre-computed GLO scale parameters, one per calendar step
    :param shapes: pre-computed GLO shape parameters, one per calendar step
    :param output_scale: one of ``compute.OUTPUT_SCALES``; "probability" returns the
        fitted cumulative probability, "bounded" returns ``2p - 1``, and "normal"
        (the default) returns the standard-normal z-score
    :return: 2-D array of transformed/fitted values, corresponding in size and shape
        to the input array
    :rtype: numpy.ndarray of floats
    :raises ValueError: if only some of the three fitting parameters are provided
    """
    return _transform_fitted(
        values,
        Distribution.loglogistic,
        data_start_year,
        calibration_start_year,
        calibration_end_year,
        periodicity,
        {"loc": locs, "scale": scales, "shape": shapes},
        output_scale,
    )


def gev_parameters(
    values: np.ndarray,
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the generalized extreme value (GEV) distribution parameters corresponding
    to an array of values, by Hosking's L-moment estimator.

    Every value participates in the fit, including zeros, as in the log-logistic fit:
    the GEV is an SPEI candidate, and SPEI's P−PET series has no physical zero mass.
    A calendar step whose L-moments are invalid for a GEV (a sample too short, a
    non-positive L-scale, or an L-skewness of magnitude 1 or more) has no fit: its
    parameters are zero and the transform reports NaN there. There is no fallback to
    another family.

    The shape is Hosking's ``k``, which is SciPy's ``genextreme`` ``c``.

    :param values: 2-D array of values, with each row representing a year containing
        twelve columns representing the respective calendar months, or 366 days per
        column as if all years were leap years; a time-major spatial block already
        folded to (years, time_steps, ``*cells``) is also accepted, and then every
        cell is fitted in one pass.
    :param data_start_year: the initial year of the input values array
    :param calibration_start_year: the initial year to use for the calibration period
    :param calibration_end_year: the final year to use for the calibration period
    :param periodicity: monthly or daily
    :return: three arrays of fitting values for the GEV distribution, with shape
        (12,) for monthly or (366,) for daily, or (time_steps, ``*cells``) for
        spatial input: location, scale, and shape
    :rtype: tuple of three numpy.ndarrays of floats (loc, scale, shape)
    """
    log = _fit_logger(
        operation="gev_parameters",
        distribution="gev",
        periodicity=str(periodicity),
        calibration_period=f"{calibration_start_year}-{calibration_end_year}",
    )
    log.info("distribution_fitting_started")

    calibration_values, time_steps_per_year, period = _calibration_block(
        values, data_start_year, calibration_start_year, calibration_end_year, periodicity
    )
    log = log.bind(calibration_period=f"{period.start_year}-{period.end_year}")

    if calibration_values.ndim > 2:
        locs, scales, shapes, valid = lmoments.fit_gev_spatial(calibration_values)
        failed_fitting_count = int(np.count_nonzero(~valid))
        total_fitting_count = time_steps_per_year * int(np.prod(calibration_values.shape[2:], dtype=np.intp))
    else:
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
        total_fitting_count = time_steps_per_year

    if _default_fallback_strategy.should_warn_high_failure_rate(failed_fitting_count, total_fitting_count):
        # not log_high_failure_rate: its text names Pearson Type III and a Gamma remedy,
        # and a GEV fit has no gamma fallback
        log.warning(
            "high_fitting_failure_rate",
            failure_count=failed_fitting_count,
            total_count=total_fitting_count,
        )
    elif failed_fitting_count:
        log.warning(
            "distribution_fitting_failures",
            failure_count=failed_fitting_count,
            total_count=total_fitting_count,
        )

    log.info("distribution_fitting_completed", output_shape=str(locs.shape))
    return locs, scales, shapes


def _gev_fit(
    values: np.ndarray,
    locs: np.ndarray,
    scales: np.ndarray,
    shapes: np.ndarray,
    output_scale: OutputScale = "normal",
) -> np.ndarray:
    """Transform values through the fitted GEV cumulative distribution.

    With parameters (loc, scale, shape ``k``) and ``z = (x − loc) / scale``,

        ``F(x) = exp(−(1 − k·z)^(1/k))``,

    evaluated as ``exp(−exp(−y))`` with ``y = −log1p(−k·z) / k`` so it stays accurate
    as ``k`` approaches zero, where ``y = z`` (the Gumbel limit, taken at ``k = 0``
    exactly). The distribution has one finite end: above ``loc + scale/k`` for
    ``k > 0`` and below it for ``k < 0``. A finite value beyond that end maps to a
    probability of 1 (``k > 0``) or 0 (``k < 0``), whose normal-scale z is infinite
    and which the index layer clips to its range.

    A position whose parameters are missing, non-finite, or non-positive in scale is
    reported as NaN.

    :param values: an array of values to transform
    :param locs: location parameter, broadcastable to ``values``
    :param scales: scale parameter, broadcastable to ``values``
    :param shapes: shape parameter ``k``, broadcastable to ``values``
    :param output_scale: one of ``compute.OUTPUT_SCALES``
    :return: transformed values, shaped like the broadcast of the parameters
    """
    if np.all(np.isnan(values)):
        return values

    valid = np.isfinite(locs) & np.isfinite(scales) & np.isfinite(shapes) & (scales > 0.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        z = (values - locs) / scales
        shape_z = shapes * z
        gumbel = shapes == 0.0  # NOSONAR (S1244) exact zero is the Gumbel limit, not a tolerance
        y = np.where(gumbel, z, -np.log1p(-shape_z) / shapes)
        probabilities = np.exp(-np.exp(-y))
    beyond_finite_end = shape_z >= 1.0
    probabilities = np.where(beyond_finite_end, np.where(shapes > 0.0, 1.0, 0.0), probabilities)

    scaled = _map_non_normal_scale(probabilities, output_scale)
    if scaled is None:
        scaled = scipy.stats.norm.ppf(probabilities)
    result: np.ndarray = np.where(valid, scaled, np.nan)
    return result


def transform_fitted_gev(
    values: np.ndarray,
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
    locs: np.ndarray | None = None,
    scales: np.ndarray | None = None,
    shapes: np.ndarray | None = None,
    output_scale: OutputScale = "normal",
) -> np.ndarray:
    """
    Fit values to a generalized extreme value (GEV) distribution and transform the
    values to corresponding normalized sigmas.

    :param values: 2-D array of values, with each row representing a year containing
        twelve columns representing the respective calendar months, or 366 columns
        representing days as if all years were leap years. A time-major spatial block
        already folded to (years, time_steps, ``*cells``) is also accepted.
    :param data_start_year: the initial year of the input values array
    :param calibration_start_year: the initial year to use for the calibration period
    :param calibration_end_year: the final year to use for the calibration period
    :param periodicity: the periodicity of the time series represented by the input data
    :param locs: pre-computed GEV location parameters, one per calendar step
    :param scales: pre-computed GEV scale parameters, one per calendar step
    :param shapes: pre-computed GEV shape parameters (Hosking's ``k``, SciPy's
        ``genextreme`` ``c``), one per calendar step
    :param output_scale: one of ``compute.OUTPUT_SCALES``; "probability" returns the
        fitted cumulative probability, "bounded" returns ``2p - 1``, and "normal"
        (the default) returns the standard-normal z-score
    :return: 2-D array of transformed/fitted values, corresponding in size and shape
        to the input array
    :rtype: numpy.ndarray of floats
    :raises ValueError: if only some of the three fitting parameters are provided
    """
    return _transform_fitted(
        values,
        Distribution.gev,
        data_start_year,
        calibration_start_year,
        calibration_end_year,
        periodicity,
        {"loc": locs, "scale": scales, "shape": shapes},
        output_scale,
    )


def transform_fitted_empirical(
    values: np.ndarray,
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
    output_scale: OutputScale = "normal",
    *,
    pool_window_days: int = 0,
    scale: int = 1,
) -> np.ndarray:
    """
    Transform values to normalized sigmas through their empirical (rank-based) probability.

    Each value is ranked against the same calendar step's Calibration Period values
    with the plotting position of the SEI R package, the oracle pinned by #1160::

        p = (1 + k) / (n + 2),  k = count(calibration values <= value)

    where n is the number of valid calibration values at that step. Ties take their
    maximum rank, and nothing is extrapolated beyond the calibration range: a value
    below the calibration minimum scores ``1 / (n + 2)`` and one at or above its
    maximum ``(n + 1) / (n + 2)``, so p never reaches 0 or 1. Zeros and negatives are
    ordinary values, with no zero mass and no support to violate, which is what lets
    a signed series be standardized (ADR-0019). There is nothing to fit, so there are
    no fitting parameters to supply or reuse.

    A calendar step with fewer than ``MIN_CALIBRATION_VALUES_FOR_EMPIRICAL`` valid
    calibration values is missing. For daily data whose non-leap years carry NaN at
    29 February, that includes 29 February unless the Calibration Period holds at least
    that many leap years; ``utils.transform_to_366day`` synthesizes a value there
    instead, so the step ranks against every calibration year.

    :param values: 2-D array of values, with each row representing a year containing
        twelve columns representing the respective calendar months, 366 columns
        representing days as if all years were leap years, or 8784 columns
        representing hours on that same calendar. A time-major spatial block
        already folded to (years, time_steps, ``*cells``) is also accepted.
    :param data_start_year: the initial year of the input values array
    :param calibration_start_year: the initial year to use for the calibration period
    :param calibration_end_year: the final year to use for the calibration period
    :param periodicity: the periodicity of the time series represented by the input data
    :param output_scale: one of ``compute.OUTPUT_SCALES``; "probability" returns the
        plotting-position probability, "bounded" returns ``2p - 1``, and "normal"
        (the default) returns the standard-normal z-score, unclipped
    :param pool_window_days: number of neighbouring days on each side of a step whose
        values join its calibration sample; zero (the default) ranks each step against
        itself, and a positive integer widens the sample by whole days at the same hour.
        Available only for hourly data, where all of 29 February is held out of every
        pooled sample because a non-leap year's hours there are synthesized. A ``scale``
        above one extends that holdout to the steps whose scaled window spans the
        synthesized day. See ``_pooled_empirical_counts``.
    :param scale: the number of steps each value was accumulated over before this call;
        only the empirical hourly path uses it, to hold out scaled values that span
        29 February. The default ``1`` matches unscaled input.
    :return: array of transformed values, corresponding in size and shape to the
        input array
    :rtype: numpy.ndarray of floats
    :raises InvalidArgumentError: if ``pool_window_days`` is not an integer from 0 through
        182, or a positive value is paired with a non-hourly periodicity
    """
    _validate_pool_window_days(pool_window_days, periodicity, Distribution.empirical, scale=scale)
    return _transform_fitted(
        values,
        Distribution.empirical,
        data_start_year,
        calibration_start_year,
        calibration_end_year,
        periodicity,
        {},
        output_scale,
        pool_window_days=pool_window_days,
        scale=scale,
    )


def _native_empirical_fit(
    values: np.ndarray, calibration_values: np.ndarray, output_scale: OutputScale
) -> np.ndarray | None:
    """Use native ranking for matching float64 columns; keep broadcasting in Python."""
    if not _native_float64(values, calibration_values) or values.shape[1:] != calibration_values.shape[1:]:
        return None
    native = _native_backend.kernels(_native, "empirical_transform")
    if native is None:
        return None
    result: np.ndarray = native.empirical_transform(
        _as_columns(calibration_values), _as_columns(values), output_scale == "normal"
    ).reshape(values.shape)
    if output_scale == "bounded":
        result *= 2.0
        result -= 1.0
    return result


def _empirical_fit(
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
    """
    # shortcut: pooled ranking stays in Python, add a Rust kernel if pooled hourly grids become hot
    native = None if pool_window_days else _native_empirical_fit(values, calibration_values, output_scale)
    if native is not None:
        return native

    # count the calibration values at or below each value one calibration year at a
    # time, so memory stays at one input-sized array whatever the record length; a
    # missing calibration value compares False and is not counted
    if pool_window_days:
        counts, valid_counts = _pooled_empirical_counts(values, calibration_values, pool_window_days, scale)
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
    missing |= valid_counts < MIN_CALIBRATION_VALUES_FOR_EMPIRICAL
    counts += 1.0
    counts /= valid_counts + 2.0
    counts[missing] = np.nan

    if output_scale == "normal":
        scipy.special.ndtri(counts, out=counts)
    elif output_scale == "bounded":
        counts *= 2.0
        counts -= 1.0

    return counts


def _pooled_empirical_counts(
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
    # Promote integers and float32 to a NaN-capable float, but keep a higher-precision
    # float as-is so distinct calibration values cannot collapse into ties.
    sample = calibration_values.astype(np.result_type(calibration_values.dtype, np.float64), copy=True)
    # A scaled value at flat position p accumulates the ``scale`` steps ending at p, so it
    # is contaminated when p lies at or after a 29 February hour and before that hour plus
    # ``scale``. Mark every such position across the flattened series the scaling ran on.
    hours_per_year = sample.shape[1]
    calendar_steps = sample.shape[0] * hours_per_year
    held_out = np.zeros(calendar_steps, dtype=bool)
    february_29_start = 59 * _HOURS_PER_DAY
    # the sample's flat positions start at its first year, but the scaled values were
    # accumulated from the record start, so a 29 February in the year before the sample
    # can still lie inside the accumulation window; start the mark far enough back
    lookback_years = (scale + _HOURS_PER_DAY - 2) // hours_per_year + 1
    for year in range(-lookback_years, sample.shape[0]):
        start = year * hours_per_year + february_29_start
        stop = start + _HOURS_PER_DAY + scale - 1
        if stop > 0:
            held_out[max(start, 0) : stop] = True
    # index sample itself: a C-order reshape of a Fortran-ordered sample is a copy
    sample[held_out.reshape(sample.shape[:2])] = np.nan
    counts = np.zeros(values.shape)
    valid_counts = np.zeros(values.shape[1:], dtype=np.int64)
    for offset in range(-pool_window_days, pool_window_days + 1):
        shifted = np.roll(sample, offset * _HOURS_PER_DAY, axis=1)
        for calibration_year in shifted:
            counts += calibration_year <= values
        valid_counts += np.count_nonzero(~np.isnan(shifted), axis=0)
    return counts, valid_counts


# normalized fitting-parameter keys, paired with the deprecated alias accepted for each
_FIT_ALTNAMES = (
    ("alpha", "alphas"),
    ("beta", "betas"),
    ("skew", "skews"),
    ("scale", "scales"),
    ("shape", "shapes"),
    ("loc", "locs"),
    ("prob_zero", "probabilities_of_zero"),
    # no alias: prob_one is new in this change, and normalization keeps a key only when
    # the table lists it, so the entry with a None alias carries it through unchanged
    ("prob_one", None),
)


def _normalize_fitting_params(params: dict[str, Any] | None) -> dict[str, Any] | None:
    """
    Compatibility shim. Convert old accepted parameter dictionaries
    into new, consistently keyed parameter dictionaries. If given
    a None object, None is returned.

    See https://github.com/monocongo/climate_indices/issues/449
    """
    if params is None:
        return params

    normed = {}
    for name, altname in _FIT_ALTNAMES:
        if params.get(name) is not None:
            normed[name] = params[name]
        elif altname in params:
            _logger.warning(
                "Using deprecated fitting parameter key %s. Use %s instead.",
                altname,
                name,
            )
            normed[name] = params[altname]
        elif name in params:
            # an explicit None means "fit this parameter from the data", so the key is
            # kept rather than dropped
            normed[name] = params[name]
    return normed


def _validate_empirical_fitting_params(
    distribution: "Distribution",
    fitting_params: dict[str, Any] | None,
) -> None:
    """
    Reject a supplied parameter mapping for the rank-based empirical distribution.

    Callers must run this before :func:`_normalize_fitting_params`, which drops
    unrecognized keys, so a typo in a parameter key would otherwise reach the
    empirical transform as an empty mapping and read as a valid parameter-free call.

    :raises InvalidArgumentError: if the distribution is empirical and the mapping is not empty
    """
    if distribution.value == "empirical" and fitting_params:
        raise InvalidArgumentError(
            "The empirical distribution has no fitting parameters; pass fitting_params=None.",
            argument_name="fitting_params",
            argument_value=str(sorted(fitting_params)),
        )


def _validate_pool_window_days(
    pool_window_days: int,
    periodicity: Periodicity,
    distribution: "Distribution",
    *,
    scale: int = 1,
) -> None:
    """
    Reject a smoothing window outside 0 through 182 days on the hourly path.

    The pooled seasonal-diurnal climatology widens an hourly empirical step's
    calibration sample to the same hour on the neighbouring days, so the option has no
    meaning for a parametric fit or a coarser calendar.

    :raises InvalidArgumentError: if the value is not an integer from 0 through 182,
        or a positive value is paired with a non-empirical distribution or non-hourly
        periodicity. The upper bound prevents repeated days in the 366-day cycle. A
        positive window is also rejected when the scaled 29 February holdout can cover
        the entire pooled window and empty some pooled samples.
    """
    if isinstance(pool_window_days, bool) or not isinstance(pool_window_days, (int, np.integer)):
        raise InvalidArgumentError(
            "pool_window_days must be a non-negative integer.",
            argument_name="pool_window_days",
            argument_value=repr(pool_window_days),
        )
    if not 0 <= pool_window_days <= 182:
        raise InvalidArgumentError(
            "pool_window_days must be between 0 and 182 to avoid repeated calendar days.",
            argument_name="pool_window_days",
            argument_value=str(pool_window_days),
        )
    if not pool_window_days:
        return
    # an invalid periodicity is its own error, not a pairing error of this option
    _require_periodicity(periodicity, "validate_pool_window_days")
    if periodicity is not Periodicity.hourly or distribution.value != "empirical":
        raise InvalidArgumentError(
            "pool_window_days is available only for hourly empirical standardization.",
            argument_name="pool_window_days",
            argument_value=str(pool_window_days),
            valid_values="0, or a positive integer with Periodicity.hourly and Distribution.empirical",
        )
    if isinstance(scale, bool) or not isinstance(scale, (int, np.integer)) or scale < 1:
        raise InvalidArgumentError(
            "scale must be a positive integer when pool_window_days is positive.",
            argument_name="scale",
            argument_value=repr(scale),
            valid_values="a positive integer",
        )
    if scale >= Periodicity.hourly.period_length - _HOURS_PER_DAY + 1:
        raise InvalidArgumentError(
            "pool_window_days cannot be combined with a scale that spans a full hourly cycle.",
            argument_name="pool_window_days",
            argument_value=str(pool_window_days),
            valid_values=f"Pooling with a scale below {Periodicity.hourly.period_length - _HOURS_PER_DAY + 1}",
        )
    held_out_days = -(-(_HOURS_PER_DAY + scale - 1) // _HOURS_PER_DAY)
    if held_out_days >= 2 * pool_window_days + 1:
        required = (held_out_days + 1) // 2
        raise InvalidArgumentError(
            "pool_window_days is too narrow for this scale: the 29 February holdout would empty some pooled samples.",
            argument_name="pool_window_days",
            argument_value=str(pool_window_days),
            # the 182-day cap leaves no accepted window once the holdout needs more than that
            valid_values=(
                f"at least {required} days for scale {scale}"
                if required <= 182
                else f"none: pooling is unavailable for scale {scale}"
            ),
        )


# canonical fitting-parameter keys every surface resolves through
_PARAMETER_KEYS: dict[str, tuple[str, ...]] = {
    "gamma": ("alpha", "beta", "prob_zero"),
    "pearson": ("prob_zero", "loc", "scale", "skew"),
    "loglogistic": ("loc", "scale", "shape"),
    "gev": ("loc", "scale", "shape"),
    "beta": ("alpha", "beta", "prob_zero", "prob_one"),
}

# the distributions fit_and_standardize() accepts: every keyed fit plus the empirical rank-based transform
_SUPPORTED_DISTRIBUTIONS: tuple[str, ...] = (*_PARAMETER_KEYS, "empirical")


def _broadcast_parameters(
    values: np.ndarray,
    parameters: dict[str, np.ndarray],
    *,
    full: bool = False,
) -> dict[str, np.ndarray]:
    """Shape period-only fit parameters for a folded (years, periods, ``*cells``) block.

    A one-dimensional (period-only) parameter is reshaped so NumPy aligns it with the
    period axis rather than the trailing cell axes. With ``full`` it is expanded to the
    block's ``(periods, *cells)`` shape, which the per-cell diagnostics index. A
    parameter that already carries its cell dimensions is passed through unchanged.
    """
    if not full and values.ndim <= 2:
        return parameters
    prepared: dict[str, np.ndarray] = {}
    for name, parameter in parameters.items():
        parameter = np.asarray(parameter)
        if full:
            # a period-only parameter must land on the period axis before it spreads
            # to the cells, or it would align with a trailing cell axis instead
            if parameter.ndim == 1 and values.ndim > 2:
                parameter = parameter.reshape((parameter.shape[0], *([1] * (values.ndim - 2))))
            # the per-cell diagnostics index every parameter at (time_step, *cell)
            parameter = np.array(np.broadcast_to(parameter, values.shape[1:]))
        elif parameter.ndim == 1:
            parameter = parameter.reshape((1, parameter.shape[0], *([1] * (values.ndim - 2))))
        prepared[name] = parameter
    return prepared


def _resolve_gamma_parameters(
    values: np.ndarray,
    params: dict[str, Any],
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
) -> dict[str, np.ndarray]:
    """Fit or take the gamma parameters, resolving the probability of zero."""
    # a mask is a missing marker, as the gamma transform treats it
    if np.ma.isMaskedArray(values):
        values = np.ma.filled(values.astype(float), np.nan)
    alphas = params.get("alpha")
    betas = params.get("beta")
    if alphas is None or betas is None:
        alphas, betas = gamma_parameters(
            values, data_start_year, calibration_start_year, calibration_end_year, periodicity
        )

    probabilities_of_zero = params.get("prob_zero")
    if probabilities_of_zero is None:
        period = resolve_calibration_period(
            data_start_year, values.shape[0], calibration_start_year, calibration_end_year, policy="clamp"
        )
        probabilities_of_zero = _calibration_probabilities_of_zero(values[period.rows, ...])

    return {"alpha": alphas, "beta": betas, "prob_zero": probabilities_of_zero}


def _resolve_pearson_parameters(
    values: np.ndarray,
    params: dict[str, Any],
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
) -> dict[str, np.ndarray]:
    """Fit or take the four Pearson Type III parameters as one set."""
    supplied = [params.get(key) for key in _PARAMETER_KEYS["pearson"]]
    if all(parameter is None for parameter in supplied):
        probabilities_of_zero, locs, scales, skews = pearson_parameters(
            values, data_start_year, calibration_start_year, calibration_end_year, periodicity
        )
    else:
        probabilities_of_zero, locs, scales, skews = cast(
            "tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]", tuple(supplied)
        )
    return {"prob_zero": probabilities_of_zero, "loc": locs, "scale": scales, "skew": skews}


def _resolve_beta_parameters(
    values: np.ndarray,
    params: dict[str, Any],
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
) -> dict[str, np.ndarray]:
    """Fit or take the beta shape parameters, resolving both boundary masses."""
    # a mask is a missing marker, as the beta transform treats it
    if np.ma.isMaskedArray(values):
        values = np.ma.filled(values.astype(float), np.nan)
    parameters: dict[str, Any] = {key: params.get(key) for key in _PARAMETER_KEYS["beta"]}

    # a missing shape parameter needs the fit, which reports both masses as well, so one
    # fit fills every parameter the caller left out. A missing mass alone is counted
    # directly: a fit for the shapes the caller already supplied would be discarded, and
    # it would emit calibration-quality warnings for a fit nobody asked for.
    if parameters["alpha"] is None or parameters["beta"] is None:
        fitted = beta_parameters(values, data_start_year, calibration_start_year, calibration_end_year, periodicity)
        for name, parameter in zip(_PARAMETER_KEYS["beta"], fitted, strict=True):
            if parameters[name] is None:
                parameters[name] = parameter
    elif parameters["prob_zero"] is None or parameters["prob_one"] is None:
        period = resolve_calibration_period(
            data_start_year, values.shape[0], calibration_start_year, calibration_end_year, policy="clamp"
        )
        calibration_values = values[period.rows, ...]
        if parameters["prob_zero"] is None:
            parameters["prob_zero"] = _calibration_probability_of(calibration_values, 0.0)
        if parameters["prob_one"] is None:
            parameters["prob_one"] = _calibration_probability_of(calibration_values, 1.0)

    # the interior values carry the rest of the probability, so a resolved mass pair
    # summing above 1 inverts the transform. A caller supplying only one mass reaches
    # this check here rather than in validate_supplied, which sees the pair unresolved.
    if np.any(np.asarray(parameters["prob_zero"], dtype=float) + np.asarray(parameters["prob_one"], dtype=float) > 1.0):
        raise ValueError(
            "Fitting parameters 'prob_zero' and 'prob_one' must not sum above 1, because the "
            "interior values carry the remaining probability"
        )

    return parameters


def _resolve_location_scale_shape_parameters(
    kind: str,
    values: np.ndarray,
    params: dict[str, Any],
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
) -> dict[str, np.ndarray]:
    """Fit or take the three (loc, scale, shape) parameters of a log-logistic or gev fit as one set."""
    # a mask is a missing marker, as the log-logistic and gev transforms treat it
    if np.ma.isMaskedArray(values):
        values = np.ma.filled(values.astype(float), np.nan)
    supplied = [params.get(key) for key in _PARAMETER_KEYS[kind]]
    if all(parameter is None for parameter in supplied):
        fit = gev_parameters if kind == "gev" else loglogistic_parameters
        locs, scales, shapes = fit(values, data_start_year, calibration_start_year, calibration_end_year, periodicity)
    else:
        locs, scales, shapes = cast("tuple[np.ndarray, np.ndarray, np.ndarray]", tuple(supplied))
    return {"loc": locs, "scale": scales, "shape": shapes}


def _validate_beta_parameters(values: np.ndarray, params: dict[str, Any]) -> None:
    """Reject invalid beta shape values, upper boundary masses, or total boundary mass."""
    for name in ("alpha", "beta"):
        parameter = params.get(name)
        if parameter is not None:
            shape = np.asarray(parameter, dtype=float)
            if np.any(~np.isnan(shape) & (~np.isfinite(shape) | (shape <= 0.0))):
                raise ValueError(f"Beta fitting parameter '{name}' must be finite and positive, or NaN")
    supplied_one = params.get("prob_one")
    if supplied_one is not None:
        _validate_probability_mass(values, supplied_one, "prob_one")
    supplied_prob_zero = params.get("prob_zero")
    if supplied_prob_zero is not None and supplied_one is not None:
        # A partially supplied pair is checked after the resolver fits the other mass.
        total = np.asarray(supplied_prob_zero, dtype=float) + np.asarray(supplied_one, dtype=float)
        if np.any(total > 1.0):
            raise ValueError(
                "Fitting parameters 'prob_zero' and 'prob_one' must not sum above 1, because the "
                "interior values carry the remaining probability"
            )


@dataclass(frozen=True, eq=False)
class FittedDistribution:
    """A distribution fitted over a Calibration Period.

    One module owns everything a fit knows: which parameters the distribution has, how
    caller-supplied ``fitting_params`` are normalized and validated, how a period-only
    parameter array is broadcast across a spatial block's cells, and how the fit is
    transformed and diagnosed. Transform calls the private numerical kernels directly;
    the public ``transform_fitted_*`` functions prepare input and resolve a fit once.
    The empirical distribution retains its Calibration Period sample in
    ``calibration_values`` and has no fitting parameters.

    ``parameters`` is keyed as the ``fitting_params`` argument accepts the fit:
    ``alpha``/``beta``/``prob_zero`` for gamma, ``alpha``/``beta``/
    ``prob_zero``/``prob_one`` for beta, ``prob_zero``/``loc``/``scale``/``skew``
    for Pearson Type III, and ``loc``/``scale``/``shape`` for the log-logistic
    (generalized logistic) and the gev (generalized extreme value).
    """

    distribution: "Distribution"
    parameters: dict[str, np.ndarray]
    periodicity: Periodicity
    calibration_values: np.ndarray | None = None
    pool_window_days: int = 0
    scale: int = 1

    @classmethod
    def validate_supplied(cls, values: np.ndarray, distribution: "Distribution", params: dict[str, Any]) -> None:
        """Reject a partial or mis-shaped caller-supplied parameter set, before any fit.

        Called before the all-missing early return as well as before a fit, so a
        caller's argument error raises from every surface regardless of whether the
        values carry any data.
        """
        kind = distribution.value
        if kind in ("gamma", "beta"):
            # gamma takes the probability of zero alone; beta takes both boundary masses
            # and the shapes as one broadcast pair. A stray prob_one on a gamma fit stays
            # ignored rather than newly rejected, as it has been (see api-changes.md).
            supplied_prob_zero = params.get("prob_zero")
            if supplied_prob_zero is not None:
                _validate_probability_mass(values, supplied_prob_zero, "prob_zero")
            alphas, betas = params.get("alpha"), params.get("beta")
            if alphas is not None or betas is not None:
                _validate_broadcastable_parameters(values.shape, (("alpha", alphas), ("beta", betas)))
            if kind == "beta":
                _validate_beta_parameters(values, params)
            return

        if kind == "empirical":
            _validate_empirical_fitting_params(distribution, params)
            return

        keys = _PARAMETER_KEYS[kind]
        supplied = [params.get(key) for key in keys]
        if any(parameter is None for parameter in supplied) and not all(parameter is None for parameter in supplied):
            label = {"pearson": "Pearson Type III", "gev": "gev"}.get(kind, "log-logistic")
            raise ValueError(
                f"At least one but not all of the {label} fitting parameters are specified -- "
                "either none or all of these must be specified"
            )
        if not all(parameter is None for parameter in supplied):
            _validate_pearson_parameter_cells(values, tuple(zip(keys, supplied, strict=True)))

    @classmethod
    def resolve(
        cls,
        values: np.ndarray,
        distribution: "Distribution",
        data_start_year: int,
        calibration_start_year: int,
        calibration_end_year: int,
        periodicity: Periodicity,
        fitting_params: dict[str, Any] | None = None,
        *,
        _validated: bool = False,
        pool_window_days: int = 0,
        scale: int = 1,
    ) -> "FittedDistribution":
        """Build a fitted distribution from the data or from the caller's parameters.

        The canonical keys of ``fitting_params`` are resolved here: a parameter left as
        None is fitted from the calibration period of ``values``; a supplied one is
        validated here and broadcast only when transforming or diagnosing values.
        Deprecated key aliases are normalized here. ``_validated`` lets an internal
        caller that already validated the supplied set skip the second validation.
        """
        if getattr(distribution, "value", None) not in _SUPPORTED_DISTRIBUTIONS:
            raise ValueError(f"Unsupported distribution: {distribution}")
        _validate_pool_window_days(pool_window_days, periodicity, distribution, scale=scale)
        _validate_empirical_fitting_params(distribution, fitting_params)
        # Padding a masked partial year discards its mask, so fill before folding.
        if distribution.value == "empirical" and np.ma.isMaskedArray(values):
            values = np.ma.filled(values.astype(float), np.nan)
        # fold a 1-D series like the transforms do, so the period-axis validation and
        # the period-to-cell broadcast see the same shape the index pipeline uses
        values = _validate_array(values, periodicity)
        params = _normalize_fitting_params(fitting_params) or {}
        if not _validated:
            cls.validate_supplied(values, distribution, params)
        kind = distribution.value
        if kind == "empirical":
            calibration_values, _, _ = _calibration_block(
                values, data_start_year, calibration_start_year, calibration_end_year, periodicity
            )
            return cls(distribution, {}, periodicity, calibration_values, pool_window_days, scale)
        if kind == "gamma":
            parameters = _resolve_gamma_parameters(
                values, params, data_start_year, calibration_start_year, calibration_end_year, periodicity
            )
        elif kind == "beta":
            parameters = _resolve_beta_parameters(
                values, params, data_start_year, calibration_start_year, calibration_end_year, periodicity
            )
        elif kind == "pearson":
            parameters = _resolve_pearson_parameters(
                values, params, data_start_year, calibration_start_year, calibration_end_year, periodicity
            )
        elif kind in ("loglogistic", "gev"):
            parameters = _resolve_location_scale_shape_parameters(
                kind, values, params, data_start_year, calibration_start_year, calibration_end_year, periodicity
            )
        else:
            raise ValueError(f"Unsupported distribution: {distribution}")
        return cls(distribution, parameters, periodicity)

    def transform(
        self,
        values: np.ndarray,
        output_scale: OutputScale = "normal",
        *,
        zero_handling: ZeroHandling = "classic",
    ) -> np.ndarray:
        """Transform values through the resolved fit without re-entering public adapters."""
        kind = self.distribution.value
        if kind != "gamma":
            # A reused fit can see different cells. Reject a mismatch before the
            # all-missing return, as the public adapters' re-validation did, but after
            # their argument checks; gamma keeps its historical early return.
            validate_output_scale(output_scale)
            _validate_zero_handling(zero_handling)
            _validate_hourly_distribution(self.periodicity, self.distribution)
            self._validate_cell_layout(_validate_array(values, self.periodicity))
        prepared, log = _prepare_transform(values, self.distribution, self.periodicity, output_scale, zero_handling)
        if prepared is None:
            return values
        return self._transform_prepared(prepared, output_scale, zero_handling, log)

    def _validate_cell_layout(self, values: np.ndarray) -> np.ndarray | None:
        """Return the fit's Calibration Period sample aligned to ``values``, if it has one."""
        if self.distribution.value == "empirical":
            sample = self.calibration_values
            if sample is None:
                raise ValueError("An empirical fit requires a Calibration Period sample")
            if sample.ndim == 2 and values.ndim > 2:
                sample = sample.reshape((sample.shape[0], sample.shape[1], *([1] * (values.ndim - 2))))
            elif sample.ndim > 2 and sample.shape[1:] != values.shape[1:]:
                raise ValueError(
                    f"The Calibration Period sample has cell dimensions {sample.shape[1:]}, "
                    f"which do not match the values' {values.shape[1:]}"
                )
            return sample

        keys: tuple[str, ...]
        if self.distribution.value in ("gamma", "beta"):
            _validate_broadcastable_parameters(
                values.shape, tuple((key, self.parameters[key]) for key in ("alpha", "beta"))
            )
            keys = ("prob_zero", "prob_one") if self.distribution.value == "beta" else ("prob_zero",)
        else:
            keys = _PARAMETER_KEYS.get(self.distribution.value, ())
        _validate_pearson_parameter_cells(values, tuple((key, self.parameters[key]) for key in keys))
        return None

    def _transform_prepared(
        self, values: np.ndarray, output_scale: OutputScale, zero_handling: ZeroHandling, log: BoundLogger
    ) -> np.ndarray:
        """Broadcast once and run the private kernel for already-prepared values."""
        kind = self.distribution.value
        sample = self._validate_cell_layout(values)
        parameters = _broadcast_parameters(values, self.parameters)
        if kind == "gamma":
            result = _gamma_fit(
                values, parameters["alpha"], parameters["beta"], parameters["prob_zero"], output_scale, zero_handling
            )
        elif kind == "pearson":
            result = _pearson_fit(
                values,
                parameters["prob_zero"],
                parameters["skew"],
                parameters["loc"],
                parameters["scale"],
                output_scale,
                zero_handling,
            )
        elif kind == "beta":
            result = _beta_fit(
                values,
                parameters["alpha"],
                parameters["beta"],
                parameters["prob_zero"],
                parameters["prob_one"],
                output_scale,
                zero_handling,
            )
        elif kind == "empirical":
            if sample is None:
                raise ValueError("An empirical fit requires a Calibration Period sample")
            result = _empirical_fit(
                values, sample, output_scale, pool_window_days=self.pool_window_days, scale=self.scale
            )
        elif kind == "gev":
            result = _gev_fit(values, parameters["loc"], parameters["scale"], parameters["shape"], output_scale)
        else:
            result = _loglogistic_fit(values, parameters["loc"], parameters["scale"], parameters["shape"], output_scale)
        log.info("distribution_transform_completed", output_shape=str(result.shape))
        return result

    def diagnostics(
        self, calibration_values: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Kolmogorov-Smirnov D, exact p-value, valid sample count and spread parameters.

        The parameters returned are the ones the per-cell diagnostics index, i.e. spread
        to ``(periods, *cells)``, so they can be reported and fed back to reproduce the
        fit.
        """
        if self.distribution.value not in ("gamma", "pearson"):
            raise ValueError(f"Unsupported distribution for diagnostics: {self.distribution}")
        parameters = _broadcast_parameters(calibration_values, self.parameters, full=True)
        if self.distribution.value == "pearson":
            locs, scales, skews = parameters["loc"], parameters["scale"], parameters["skew"]
            parameters_valid = ~((locs == 0) & (scales == 0) & (skews == 0))
            parameters_valid &= np.isfinite(locs) & np.isfinite(scales) & np.isfinite(skews) & (scales > 0)
            statistics = _ks_fit_diagnostics(
                calibration_values,
                parameters_valid,
                lambda sample, index: scipy.stats.pearson3.cdf(
                    sample,
                    float(skews[index]),
                    loc=float(locs[index]),
                    scale=float(scales[index]),
                ),
            )
            return (*statistics, parameters)

        alphas, betas = parameters["alpha"], parameters["beta"]
        parameters_valid = np.isfinite(alphas) & np.isfinite(betas) & (alphas > 0) & (betas > 0)
        statistics = _ks_fit_diagnostics(
            calibration_values,
            parameters_valid,
            lambda sample, index: scipy.special.gammainc(
                float(alphas[index]), sample.astype(float) / float(betas[index])
            ),
        )
        return (*statistics, parameters)


def _pearson_lost_valid_fraction(
    values: np.ndarray, parameters: dict[str, np.ndarray], standardized: np.ndarray | None = None
) -> float:
    """Fraction of valid input values lost by an actual or predicted Pearson transform.

    If transformed values are supplied, count their newly missing values directly.
    Otherwise, predict the loss from the fitted CDF and the transform's masks.
    The transform turns a value below 0.0005 into a finite sentinel wherever the zero
    mass is defined (``_pearson_fit``'s zero and trace masks), so only a NaN fitted CDF
    at or above that threshold is lost. A NaN zero mass loses every value. This mirrors
    the transform's NaN pattern, so the fall back is decided from the fit outcome
    without producing standardized values.
    """
    valid = ~np.isnan(values)
    if not valid.any():
        return 0.0
    if standardized is not None:
        return float(np.count_nonzero(np.isnan(standardized[valid]))) / float(np.count_nonzero(valid))
    parameters = _broadcast_parameters(values, parameters)
    probabilities_of_zero = np.broadcast_to(np.asarray(parameters["prob_zero"], dtype=float), values.shape)
    skews = np.asarray(parameters["skew"], dtype=float)
    locs = np.asarray(parameters["loc"], dtype=float)
    scales = np.asarray(parameters["scale"], dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        cdf = scipy.stats.pearson3.cdf(values, skews, loc=locs, scale=scales)
        minimums_possible = _minimum_possible(skews, locs, scales)
    # mirror _pearson_fit's masks: a value at or below the lower support and a value at
    # or above the upper one are pinned to a finite sentinel just like a zero or trace
    # value, so none of them counts as lost even when the fitted CDF is NaN there
    placed = (
        ((values < 0.0005) & np.isfinite(probabilities_of_zero))
        | ((values <= minimums_possible) & (skews >= 0))
        | ((values >= minimums_possible) & (skews < 0))
    )
    lost = (np.isnan(cdf) & ~placed) | np.isnan(probabilities_of_zero)
    return float(np.count_nonzero(lost & valid)) / float(np.count_nonzero(valid))


def _resolve_pearson_with_fallback(
    values: np.ndarray,
    distribution: Distribution,
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
    fitting_params: dict[str, Any] | None,
    *,
    fallback_to_gamma: bool,
    fallback_context: str,
    transform: Callable[[FittedDistribution, np.ndarray], np.ndarray] | None = None,
) -> tuple[FittedDistribution, np.ndarray | None]:
    """Resolve one whole-block fallback decision and report the distribution used.

    Only a DistributionFittingError during fit resolution or excessive loss permits
    fallback. Transform errors, argument errors, and warnings propagate.
    The transform path measures its actual lost values; diagnostics uses the mirrored
    CDF masks without running a transform (#1216).
    This is the only distinction between the two paths' fallback measurements.
    """
    if values.ndim == 1:
        values = _validate_array(values, periodicity)
    try:
        fitted = FittedDistribution.resolve(
            values,
            distribution,
            data_start_year,
            calibration_start_year,
            calibration_end_year,
            periodicity,
            fitting_params,
        )
    except DistributionFittingError as exc:
        if not fallback_to_gamma:
            raise
        reason = str(exc)
    else:
        standardized = transform(fitted, values) if transform is not None else None
        if not fallback_to_gamma:
            return fitted, standardized
        lost_fraction = _pearson_lost_valid_fraction(values, fitted.parameters, standardized)
        if lost_fraction > _default_fallback_strategy.max_nan_percentage:
            reason = "Pearson distribution fitting resulted in excessive missing values"
        else:
            return fitted, standardized

    _default_fallback_strategy.log_fallback_warning(reason, context=fallback_context)
    fitted = FittedDistribution.resolve(
        values,
        Distribution.gamma,
        data_start_year,
        calibration_start_year,
        calibration_end_year,
        periodicity,
    )
    return fitted, transform(fitted, values) if transform is not None else None


def fit_and_standardize(
    values: np.ndarray,
    distribution: "Distribution",
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
    fitting_params: dict[str, Any] | None = None,
    *,
    fallback_to_gamma: bool = False,
    fallback_context: str = "",
    output_scale: OutputScale = "normal",
    zero_handling: ZeroHandling = "classic",
    pool_window_days: int = 0,
    scale: int = 1,
) -> np.ndarray:
    """
    Fit values to the specified distribution and transform the values to the
    corresponding normalized sigmas.

    This is the single seam where the fitting-based indices (SPI, SPEI) own the
    fitting-parameter normalization, the gamma/Pearson dispatch, and the policy of
    falling back from a failed Pearson Type III fit to gamma. ``fallback_to_gamma``
    makes that policy a parameter of the call rather than a copy of this branch in
    each index function; the indices pass ``False`` unless they intend to fall back.

    Args:
        values: 2-D array of scaled values, with each row typically representing a
            year containing twelve columns representing the respective calendar
            months, or 366 days per column as if all years were leap years; a
            time-major spatial block with more than two dimensions is also accepted.
        distribution: The distribution to fit the values to: gamma, beta, Pearson Type III,
            the generalized logistic ("loglogistic") that SPEI standardizes with, the
            generalized extreme value ("gev"), or
            the empirical (rank-based) distribution, which fits nothing; see
            :func:`transform_fitted_empirical`. Beta is the bounded [0, 1] family,
            fitted over the interior values with a point mass at each boundary.
        data_start_year: The initial year of the input values array.
        calibration_start_year: The initial year to use for the calibration period.
        calibration_end_year: The final year to use for the calibration period.
        periodicity: The type of time series represented by the input data: monthly
            (12 time steps per year), daily (366), or hourly (8784), where hourly
            accepts only the empirical distribution.
        fitting_params: Optional dictionary of pre-computed distribution fitting
            parameters, with the keys "alpha" and "beta" (and optionally
            "prob_zero") when fitting to gamma or beta, "prob_one" as well when
            fitting to beta, "prob_zero", "loc", "scale", and
            "skew" when fitting to Pearson Type III, and "loc", "scale", and "shape"
            when fitting to log-logistic or gev. Deprecated aliases such as
            "alphas" and "probabilities_of_zero" are accepted, and an explicit None
            means "fit this parameter from the data". A gamma fit without
            "prob_zero" computes it over the calibration period.
        fallback_to_gamma: Whether to fall back to the gamma distribution when a
            Pearson Type III fit fails or loses too many of the input's valid
            values; input that was already missing does not count. The fall back
            fits gamma to the scaled input, and the decision is made once for the
            whole input block, not per grid cell.
        fallback_context: Context included in the fall-back warning log message.
        output_scale: One of ``compute.OUTPUT_SCALES``. "normal" (the default)
            returns the standard-normal z-score, "probability" the fitted
            cumulative probability in [0, 1], and "bounded" ``2p - 1`` in [-1, 1].
        zero_handling: Where a zero accumulation is placed within the zero mass,
            one of "classic" (the default), "center_of_mass", or "mean_zero"; see
            ADR-0015. A gamma fall back applies the same mode. The log-logistic, gev and
            empirical distributions have no zero mass, so the mode does not apply to
            them, and beta applies the mode to both of its boundary masses,
            mirroring the mass at 1 about 1/2.
        pool_window_days: Number of neighbouring days on each side of a step whose values
            join its empirical calibration sample; zero (the default) keeps the shipped
            hourly hour x day-of-year strata. Available only for hourly empirical
            standardization, which widens the sample by whole days at the same hour and
            holds 29 February out of every pooled sample.
        scale: The number of steps each value was accumulated over before this call; the
            empirical hourly path uses it to extend the 29 February holdout to scaled
            values whose window spans the synthesized day. The default ``1`` matches
            unscaled input.

    Returns:
        2-D array of transformed/fitted values, corresponding in size and shape to
        the input array.

    Raises:
        InvalidArgumentError: If ``output_scale`` is not one of ``compute.OUTPUT_SCALES``,
            if ``fitting_params`` is given with the empirical distribution, if
            ``pool_window_days`` is not an integer from 0 through 182 or a positive value is
            paired with a non-hourly or non-empirical call, or a beta
            fit is given a value outside [0, 1] beyond the rounding tolerance of a
            windowed mean.
        ValueError: If the distribution is none of gamma, beta, Pearson Type III,
            log-logistic, gev, or empirical, ``zero_handling`` is not one of the three modes, a beta
            mass pair sums above 1, or a Pearson
            ``fitting_params`` set is partial or does not carry the period (and cell) axes.
        PeriodicityError: If ``periodicity`` is not a ``Periodicity`` member.
    """
    validate_output_scale(output_scale)
    _validate_zero_handling(zero_handling)

    # validate the distribution before any .value dereference, so a malformed or
    # unsupported input gets the ValueError documented above rather than an
    # AttributeError; the branches below need no further distribution check
    if getattr(distribution, "value", None) not in _SUPPORTED_DISTRIBUTIONS:
        raise ValueError(f"Unsupported distribution: {distribution}")

    # an hourly calendar step carries too few calibration values to fit, so only the
    # rank transform standardizes it; this seam is public, so the rule lives here as
    # well as in indices.standardized_index (ADR-0019, #1177)
    if periodicity is Periodicity.hourly and distribution.value != "empirical":
        raise InvalidArgumentError(
            "Hourly periodicity supports only the empirical distribution.",
            argument_name="distribution",
            argument_value=str(distribution),
            valid_values="Distribution.empirical",
        )

    # reject a reversed window here, before the dispatch: a complete supplied
    # parameter set skips the resolver calls inside the transforms, so without this
    # an index would transform values for a reversed Calibration Period instead of
    # rejecting it. A window the record does not cover still clamps, as the fits do.
    resolve_calibration_period(
        data_start_year, values.shape[0], calibration_start_year, calibration_end_year, policy="clamp"
    )

    _validate_empirical_fitting_params(distribution, fitting_params)
    _validate_pool_window_days(pool_window_days, periodicity, distribution, scale=scale)

    # rank-based: the calibration sample is the fit, so there is no parameter set to
    # reuse, and zeros are ordinary values with no zero mass for zero_handling to place
    if distribution.value == "empirical":
        if is_all_missing(values):
            _require_periodicity(periodicity, "fit_and_standardize", values.ndim)
            return values
        return _transform_fitted(
            values,
            distribution,
            data_start_year,
            calibration_start_year,
            calibration_end_year,
            periodicity,
            {},
            output_scale,
            pool_window_days=pool_window_days,
            scale=scale,
        )

    # an all-missing input has nothing to fit, so return it before any fit: a direct
    # caller must not see a MissingDataWarning or a fit-failure event from it. Validate
    # a supplied parameter set first, as the transforms do, so an argument error still
    # raises regardless of whether the values carry any data.
    if distribution.value in _PARAMETER_KEYS and is_all_missing(values):
        params = _normalize_fitting_params(fitting_params) or {}
        FittedDistribution.validate_supplied(_validate_array(values, periodicity), distribution, params)
        return values

    if distribution.value in ("gamma", "loglogistic", "gev", "beta"):
        # the GLO is the SPEI reference distribution, and the GEV a candidate for it: P−PET
        # is offset and has no physical zero mass, so neither has a zero-placement mode
        # and zero_handling is not applied on that branch (the transform ignores it).
        # Gamma and beta each
        # place their own boundary mass; beta's second mass at 1 mirrors the one at 0.
        fitted = FittedDistribution.resolve(
            values,
            distribution,
            data_start_year,
            calibration_start_year,
            calibration_end_year,
            periodicity,
            fitting_params,
        )
        return fitted.transform(values, output_scale, zero_handling=zero_handling)

    _, standardized = _resolve_pearson_with_fallback(
        values,
        distribution,
        data_start_year,
        calibration_start_year,
        calibration_end_year,
        periodicity,
        fitting_params,
        fallback_to_gamma=fallback_to_gamma,
        fallback_context=fallback_context,
        transform=lambda fitted, prepared: fitted.transform(prepared, output_scale, zero_handling=zero_handling),
    )
    if standardized is None:
        raise RuntimeError("Pearson standardization returned no transformed values")
    return standardized


def _fitted_zero_mass(
    distribution: "Distribution", parameters: dict[str, np.ndarray], dtype: "np.typing.DTypeLike" = np.float64
) -> np.ndarray:
    """The fitted mixed-CDF mass of a zero accumulation for ``FitDiagnostics.zero_mass``."""
    if distribution is Distribution.pearson:
        return _pearson_zero_mass(
            parameters["prob_zero"], parameters["loc"], parameters["scale"], parameters["skew"], dtype=dtype
        )
    # a gamma zero mass is the probability of zero, copied so the two fields share no buffer
    return parameters["prob_zero"].copy()


@dataclass(frozen=True, eq=False)
class FitDiagnostics:
    """Per-calendar-step diagnostics for a fitted distribution.

    Each array is shaped ``(time_steps,)`` for a single series and
    ``(time_steps, ``*cells``)`` for a spatial block. ``parameters`` maps the canonical
    ``fitting_params`` keys to the arrays that produced the fit, so it can be passed
    straight back to :func:`fit_and_standardize` (or to ``spi`` /
    ``standardized_index``) to reproduce it.
    """

    #: The distribution actually used, after any Pearson-to-gamma fall back.
    distribution: "Distribution"
    #: The fitted parameters, keyed as ``fitting_params`` accepts them:
    #: ``alpha``/``beta``/``prob_zero`` for gamma, and
    #: ``prob_zero``/``loc``/``scale``/``skew`` for Pearson Type III.
    parameters: dict[str, np.ndarray]
    #: Probability of a zero accumulation, per calendar step, computed over the
    #: calibration period's non-missing values for both distributions, or the
    #: ``prob_zero`` supplied in ``fitting_params`` for the distribution requested;
    #: a Pearson-to-gamma fall back computes its own. For gamma, NaN marks a step
    #: without calibration data, and the transform clamps an all-zero step's mass
    #: to 0, which this field reports as 1.0.
    prob_zero: np.ndarray
    #: Number of non-missing, non-zero calibration values entering the
    #: Kolmogorov-Smirnov test.
    n_valid: np.ndarray
    #: Kolmogorov-Smirnov D statistic of the fit, missing where the step has no
    #: valid sample or no usable fitted parameters.
    ks_statistic: np.ndarray
    #: Exact Kolmogorov-Smirnov p-value, on the same eligibility as
    #: ``ks_statistic``. It is computed for every eligible calendar step (and cell),
    #: unlike the goodness-of-fit warning path, which skips the exact p-value for
    #: clearly acceptable fits; retrieving it is therefore more expensive.
    ks_p_value: np.ndarray
    #: Whether a Pearson Type III fit fell back to gamma.
    fell_back_to_gamma: bool
    #: The fitted mixed-CDF mass of a zero accumulation, per calendar step: ``prob_zero``
    #: for gamma, and for Pearson Type III ``prob_zero`` plus the fitted mass below zero,
    #: ``p0 + (1 - p0) F(0)`` (ADR-0015, decision 10). It equals ``prob_zero`` where the
    #: fitted support starts at or above zero and where there is no usable fit. The
    #: transform scores a zero there, with two exceptions: a classic zero at a support
    #: limit is pinned to the limit, and an all-zero gamma step reports 1.0 here while
    #: the transform scores its zeros at 0.
    #: It is last and optional so that a construction without it keeps working: it is then
    #: derived from ``parameters`` at float64, as :func:`fit_diagnostics` derives it at the
    #: values' dtype.
    #: :func:`climate_indices.suitability.pit_uniformity` takes it for given parameters,
    #: not for ones the library fitted from the data (ADR-0015).
    zero_mass: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Derive the zero mass of a construction that omits it."""
        if self.zero_mass is None:
            # frozen: the one place the field is set after construction
            object.__setattr__(self, "zero_mass", _fitted_zero_mass(self.distribution, self.parameters))


def _ks_fit_diagnostics(
    calibration_values: np.ndarray,
    parameters_valid: np.ndarray,
    cdf_for_series: Callable[[np.ndarray, tuple[int, ...]], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-series Kolmogorov-Smirnov D, exact p-value, and valid sample count.

    The sample is the calibration period's non-missing, non-zero values, matching the
    goodness-of-fit warnings. Unlike that path, which skips the exact p-value for
    clearly acceptable fits, the p-value is computed for every eligible series; on a
    large grid the per-cell SciPy calls make this the dominant cost.

    Args:
        calibration_values: Calibration data, shaped (years, time_steps) or
            (years, time_steps, ``*cells``).
        parameters_valid: Per (time step, cell) flag marking usable fitted parameters.
        cdf_for_series: Fitted CDF for one series' sorted sample and its index.

    Returns:
        The D statistic, p-value, and valid sample count, each shaped
        (time_steps,) or (time_steps, ``*cells``).
    """
    shape = (calibration_values.shape[1], *calibration_values.shape[2:])
    n_valid = np.zeros(shape, dtype=np.intp)
    ks_statistic = np.full(shape, np.nan)
    ks_p_value = np.full(shape, np.nan)

    # a missing or zero calibration value does not enter the fit, and +inf sorts it
    # past every cell's valid sample along the year axis
    valid_mask = ~np.isnan(calibration_values) & (calibration_values != 0)
    sorted_values = np.sort(np.where(valid_mask, calibration_values, np.inf), axis=0)
    valid_counts = valid_mask.sum(axis=0)

    for index in np.ndindex(shape):
        count = int(valid_counts[index])
        n_valid[index] = count
        if count == 0 or not parameters_valid[index]:
            continue
        sample = sorted_values[(slice(0, count),) + index]
        cdf_values = cdf_for_series(sample, index)
        # the same D statistic and exact p-value the goodness-of-fit warnings use
        ks_statistic[index] = _ks_d_statistic(sample, cdf_values)
        ks_p_value[index] = float(_ks_exact_p_value(sample, cdf_values))

    return ks_statistic, ks_p_value, n_valid


def fit_diagnostics(
    values: np.ndarray,
    distribution: "Distribution",
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
    fitting_params: dict[str, Any] | None = None,
    *,
    fallback_to_gamma: bool = False,
    fallback_context: str = "",
) -> FitDiagnostics:
    """Fit values to a distribution and report per-calendar-step fit diagnostics.

    This is the audit surface for the fitting-based indices: it returns the fitted
    parameters in the same keys :func:`fit_and_standardize` accepts, the probability of
    zero, the number of valid calibration values, and the Kolmogorov-Smirnov D
    statistic and exact p-value for every calendar step (and every cell, for a folded
    spatial block). It does not transform the values and does not change the value any
    index returns.

    Args:
        values: 2-D (years, periods) array of scaled values, or a folded time-major
            spatial block with more than two dimensions, shaped
            (years, periods, ``*cells``).
        distribution: The distribution to fit the values to.
        data_start_year: The initial year of the input values array.
        calibration_start_year: The initial year to use for the calibration period.
        calibration_end_year: The final year to use for the calibration period.
        periodicity: Monthly or daily time steps.
        fitting_params: Optional pre-computed fitting parameters, with the same keys
            :func:`fit_and_standardize` accepts; deprecated aliases are normalized. A
            parameter left as None is fitted from the data.
        fallback_to_gamma: Whether to report the gamma fall back when a Pearson Type
            III fit fails or loses too many of the input's valid values, matching the
            ``spi``/``standardized_index`` policy. A value that was already missing
            does not count against the fit.
        fallback_context: Context included in the fall-back warning log message.

    Returns:
        A :class:`FitDiagnostics` whose ``parameters`` arrays can be fed back through
        ``fitting_params`` to reproduce the fit.

    Raises:
        ValueError: If the distribution is neither gamma nor Pearson Type III, or a
            Pearson ``fitting_params`` set is partial or does not carry the period
            (and cell) axes.
    """
    if distribution.value not in ("gamma", "pearson"):
        raise ValueError(f"Unsupported distribution: {distribution}")
    # a mask is a missing marker: make it the explicit NaN the diagnostics read
    if np.ma.isMaskedArray(values):
        values = np.ma.filled(values.astype(float), np.nan)
    values = _validate_array(values, periodicity)

    period = resolve_calibration_period(
        data_start_year, values.shape[0], calibration_start_year, calibration_end_year, policy="clamp"
    )
    calibration_values = values[period.rows, ...]

    fell_back_to_gamma = False
    if distribution.value == "pearson":
        fitted, _ = _resolve_pearson_with_fallback(
            values,
            distribution,
            data_start_year,
            calibration_start_year,
            calibration_end_year,
            periodicity,
            fitting_params,
            fallback_to_gamma=fallback_to_gamma,
            fallback_context=fallback_context,
        )
        fell_back_to_gamma = fitted.distribution is Distribution.gamma
    else:
        fitted = FittedDistribution.resolve(
            values,
            distribution,
            data_start_year,
            calibration_start_year,
            calibration_end_year,
            periodicity,
            fitting_params,
        )

    ks_statistic, ks_p_value, n_valid, parameters = fitted.diagnostics(calibration_values)
    return FitDiagnostics(
        distribution=fitted.distribution,
        parameters=parameters,
        prob_zero=parameters["prob_zero"],
        n_valid=n_valid,
        ks_statistic=ks_statistic,
        ks_p_value=ks_p_value,
        fell_back_to_gamma=fell_back_to_gamma,
        zero_mass=_fitted_zero_mass(fitted.distribution, parameters, values.dtype),
    )
