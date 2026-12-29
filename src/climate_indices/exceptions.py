"""Custom exception hierarchy for the climate_indices library.

This module defines all exception types used throughout the library, enabling
users to catch all library-specific errors with a single handler.
"""

from __future__ import annotations

import sys
import warnings
from types import ModuleType
from typing import Any, NoReturn

__all__ = [
    "ClimateIndicesError",
    "ConvergenceError",
    "DataShapeError",
    "DistributionFittingError",
    "InsufficientDataError",
    "PearsonFittingError",
    "PeriodicityError",
    "DimensionMismatchError",
    "CoordinateValidationError",
    "InputTypeError",
    "InvalidArgumentError",
    "ClimateIndicesWarning",
    "MissingDataWarning",
    "ShortCalibrationWarning",
    "CalibrationPeriodClampedWarning",
    "GoodnessOfFitWarning",
    "InputAlignmentWarning",
    "OverlappingEventsWarning",
    "BetaFeatureWarning",
    "ClimateIndicesDeprecationWarning",
    "emit_deprecation_warning",
    "wrap_value_error",
]

# private constant for constructing migration guide URLs
_MIGRATION_GUIDE_URL_BASE = "https://climate-indices.readthedocs.io/en/stable/deprecations/"


class ClimateIndicesError(Exception):
    """Base exception for all climate_indices library errors.

    Catch this exception to handle any error raised by the library.
    """

    pass


class DistributionFittingError(ClimateIndicesError):
    """Base exception for distribution fitting failures.

    Raised when statistical distribution fitting operations fail due to
    data quality issues or numerical problems.

    Attributes:
        distribution_name: Name of the distribution that failed (e.g., "gamma", "pearson3")
        input_shape: Shape of the input array that caused the failure
        parameters: Dictionary of parameter names to summarized values
        suggestion: Suggested alternative approach or distribution to try
        underlying_error: The original exception that caused the failure
    """

    def __init__(
        self,
        message: str,
        *,
        distribution_name: str | None = None,
        input_shape: tuple[int, ...] | None = None,
        parameters: dict[str, str] | None = None,
        suggestion: str | None = None,
        underlying_error: Exception | None = None,
    ) -> None:
        super().__init__(message)
        self.distribution_name = distribution_name
        self.input_shape = input_shape
        self.parameters = parameters
        self.suggestion = suggestion
        self.underlying_error = underlying_error


class InsufficientDataError(DistributionFittingError):
    """Raised when there is insufficient data for distribution fitting.

    This exception includes context about how much valid data was found
    versus what is required for reliable distribution fitting.

    Attributes:
        non_zero_count: Number of non-zero values found in the data
        required_count: Minimum number of values required for fitting
    """

    def __init__(
        self,
        message: str,
        non_zero_count: int | None = None,
        required_count: int | None = None,
    ) -> None:
        super().__init__(message)
        self.non_zero_count = non_zero_count
        self.required_count = required_count


class PearsonFittingError(DistributionFittingError):
    """Raised when Pearson Type III distribution fitting fails.

    This exception wraps underlying numerical errors that occur during
    the Pearson Type III fitting process.

    Attributes:
        underlying_error: The original exception that caused the fitting failure
    """

    def __init__(
        self,
        message: str,
        underlying_error: Exception | None = None,
    ) -> None:
        super().__init__(message)
        self.underlying_error = underlying_error


class ConvergenceError(DistributionFittingError):
    """Raised when a numerical fitting algorithm fails to converge.

    This exception is raised when iterative algorithms (e.g., L-moments
    estimation, maximum likelihood fitting) do not converge within the
    allowed number of iterations or produce numerically unstable results.

    Attributes:
        algorithm: Name of the algorithm that failed to converge
        iterations: Number of iterations attempted before failure
    """

    def __init__(
        self,
        message: str,
        *,
        algorithm: str | None = None,
        iterations: int | None = None,
        distribution_name: str | None = None,
        underlying_error: Exception | None = None,
    ) -> None:
        super().__init__(
            message,
            distribution_name=distribution_name,
            underlying_error=underlying_error,
        )
        self.algorithm = algorithm
        self.iterations = iterations


class CoordinateValidationError(ClimateIndicesError):
    """Raised when coordinate validation fails.

    This exception is raised when coordinate values are invalid, missing,
    or don't meet the requirements for index computation.

    Attributes:
        coordinate_name: Name of the coordinate that failed validation
        reason: Specific reason why the coordinate is invalid
    """

    def __init__(
        self,
        message: str,
        coordinate_name: str | None = None,
        reason: str | None = None,
    ) -> None:
        super().__init__(message)
        self.coordinate_name = coordinate_name
        self.reason = reason


class DimensionMismatchError(CoordinateValidationError):
    """Raised when required named dimensions are missing or incompatible.

    This exception is raised when an input DataArray does not carry the
    dimension structure the computation expects, e.g. a missing time
    dimension. Unlike :class:`DataShapeError` (which applies to raw NumPy
    array shapes), this applies to xarray named dimensions.

    A specialization of :class:`CoordinateValidationError`, so handlers that
    already catch that type keep catching these failures -- the same
    relationship :class:`PeriodicityError` has with
    :class:`InvalidArgumentError`.

    Attributes:
        expected_dims: The expected dimension structure
        actual_dims: The actual dimension structure found
    """

    def __init__(
        self,
        message: str,
        expected_dims: Any = None,
        actual_dims: Any = None,
        *,
        coordinate_name: str | None = None,
        reason: str | None = None,
    ) -> None:
        super().__init__(message, coordinate_name=coordinate_name, reason=reason)
        self.expected_dims = expected_dims
        self.actual_dims = actual_dims


class InputTypeError(ClimateIndicesError):
    """Raised when input has incorrect type.

    This exception is raised when an argument has the wrong type and
    cannot be coerced to the expected type.

    Attributes:
        expected_type: The type that was expected
        actual_type: The actual type received
    """

    def __init__(
        self,
        message: str,
        expected_type: type | None = None,
        actual_type: type | None = None,
    ) -> None:
        super().__init__(message)
        self.expected_type = expected_type
        self.actual_type = actual_type


class InvalidArgumentError(ClimateIndicesError):
    """Raised when an argument value is outside the valid range or set.

    This exception is raised when function arguments have the correct type
    but invalid values (e.g., a scale below the valid minimum).

    Attributes:
        argument_name: Name of the argument that failed validation
        argument_value: The invalid value that was provided (stringified)
        valid_values: Human-readable description of valid range or set
    """

    def __init__(
        self,
        message: str,
        *,
        argument_name: str | None = None,
        argument_value: str | None = None,
        valid_values: str | None = None,
    ) -> None:
        super().__init__(message)
        self.argument_name = argument_name
        self.argument_value = argument_value
        self.valid_values = valid_values


class PeriodicityError(InvalidArgumentError):
    """Raised when an invalid or unsupported periodicity value is provided.

    This is a specialization of InvalidArgumentError for the common case
    of periodicity validation failures across compute, indices, and CLI
    modules. The periodicity argument must be a valid Periodicity enum
    member (monthly, daily, or hourly).

    Attributes:
        periodicity_value: The invalid periodicity value that was provided
    """

    def __init__(
        self,
        message: str,
        *,
        periodicity_value: str | None = None,
    ) -> None:
        super().__init__(
            message,
            argument_name="periodicity",
            argument_value=periodicity_value,
            valid_values="Periodicity.monthly, Periodicity.daily, Periodicity.hourly",
        )
        self.periodicity_value = periodicity_value


class DataShapeError(ClimateIndicesError):
    """Raised when input array shape does not match expected structure.

    This exception is raised when NumPy arrays have shapes that cannot
    be reshaped or processed for the given computation. Unlike
    :class:`DimensionMismatchError` (which applies to xarray named
    dimensions), this applies to raw array shape validation.

    Attributes:
        expected_shape: Description of the expected shape (e.g., "(years, 12)")
        actual_shape: The actual shape of the input array
    """

    def __init__(
        self,
        message: str,
        *,
        expected_shape: str | None = None,
        actual_shape: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__(message)
        self.expected_shape = expected_shape
        self.actual_shape = actual_shape


# Warning Classes


class ClimateIndicesWarning(UserWarning):
    """Base warning for all climate_indices library data quality warnings.

    Users can filter all library warnings by catching this category:
        warnings.filterwarnings("ignore", category=ClimateIndicesWarning)
    """

    pass


class OverlappingEventsWarning(ClimateIndicesWarning):
    """Reliability event intervals overlap; validation retains every event."""


class MissingDataWarning(ClimateIndicesWarning):
    """Warning issued when calibration period has excessive missing data.

    Raised when the proportion of missing values exceeds the configured
    threshold (default 20%). High missing data rates may reduce the
    reliability of distribution fitting and index calculations.

    Attributes:
        missing_ratio: The actual proportion of missing values (0.0 to 1.0)
        threshold: The configured threshold for triggering this warning
    """

    def __init__(
        self,
        message: str,
        *,
        missing_ratio: float | None = None,
        threshold: float | None = None,
    ) -> None:
        super().__init__(message)
        self.missing_ratio = missing_ratio
        self.threshold = threshold


class ShortCalibrationWarning(ClimateIndicesWarning):
    """Warning issued when calibration period is shorter than recommended.

    Raised when the calibration period length falls below the minimum
    recommended duration (default 30 years). Shorter calibration periods
    may not capture the full range of climate variability, affecting
    distribution parameter stability.

    Attributes:
        actual_years: The actual length of the calibration period in years
        required_years: The minimum recommended calibration period length
    """

    def __init__(
        self,
        message: str,
        *,
        actual_years: int | None = None,
        required_years: int | None = None,
    ) -> None:
        super().__init__(message)
        self.actual_years = actual_years
        self.required_years = required_years


class CalibrationPeriodClampedWarning(ClimateIndicesWarning):
    """Warning issued when a different calibration period is used than requested.

    A distribution fit clamps a requested window the record does not cover: it fits
    the whole record, or, for a window ending one year past the record, cuts the
    window at the record's last year. The result is valid, but its parameters come
    from the years named in ``effective_years``, not the ones asked for.

    Supplied gamma or beta shapes without their boundary masses are not refitted:
    only the missing masses are counted over ``effective_years``.

    Attributes:
        requested_years: The requested window as an inclusive ``(start, end)`` year pair
        effective_years: The inclusive ``(start, end)`` year pair used instead
    """

    def __init__(
        self,
        message: str,
        *,
        requested_years: tuple[int, int] | None = None,
        effective_years: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(message)
        self.requested_years = requested_years
        self.effective_years = effective_years


class GoodnessOfFitWarning(ClimateIndicesWarning):
    """Warning issued when distribution fit quality is poor.

    Raised when Kolmogorov-Smirnov goodness-of-fit tests indicate that
    the fitted distribution does not adequately represent the empirical
    data. This aggregates poor fits across multiple time steps to avoid
    warning floods.

    Attributes:
        distribution_name: Name of the distribution that fits poorly
        p_value: Typical p-value from KS tests (if single step) or None
        threshold: The p-value threshold used for determining poor fit
        poor_fit_count: Number of time steps with poor fit
        total_steps: Total number of time steps evaluated
    """

    def __init__(
        self,
        message: str,
        *,
        distribution_name: str | None = None,
        p_value: float | None = None,
        threshold: float | None = None,
        poor_fit_count: int | None = None,
        total_steps: int | None = None,
    ) -> None:
        super().__init__(message)
        self.distribution_name = distribution_name
        self.p_value = p_value
        self.threshold = threshold
        self.poor_fit_count = poor_fit_count
        self.total_steps = total_steps


class InputAlignmentWarning(ClimateIndicesWarning):
    """Warning issued when input alignment drops data points.

    Raised when aligning multiple input DataArrays (e.g., precipitation and
    PET for SPEI) results in dropped time steps due to non-overlapping
    time coordinates. This warns the user that the computation will use
    only the intersection of input time ranges.

    Attributes:
        original_size: Number of time steps in the primary input before alignment
        aligned_size: Number of time steps after alignment (intersection size)
        dropped_count: Number of time steps dropped during alignment
    """

    def __init__(
        self,
        message: str,
        *,
        original_size: int | None = None,
        aligned_size: int | None = None,
        dropped_count: int | None = None,
    ) -> None:
        super().__init__(message)
        self.original_size = original_size
        self.aligned_size = aligned_size
        self.dropped_count = dropped_count


class BetaFeatureWarning(ClimateIndicesWarning):
    """Warning for features marked as beta/experimental.

    Beta features have stable behavior within a minor version but their API
    surface (parameter names, return types, metadata attributes) may change
    in future minor releases. From 3.1.0, the compound xarray Dataset routes
    and eager event catalogs remain beta and emit this warning (ADR-0012,
    ADR-0022). The DataArray index APIs are stable and do not emit it.
    The warning remains public so existing imports and filters keep working.

    Users can suppress beta warnings via:
        warnings.filterwarnings("ignore", category=BetaFeatureWarning)
    """

    pass


class ClimateIndicesDeprecationWarning(ClimateIndicesWarning, DeprecationWarning):
    """Warning for deprecated features scheduled for removal.

    This warning class dual-inherits from both ClimateIndicesWarning and
    DeprecationWarning, enabling users to filter by either category:

        # filter all library warnings
        warnings.filterwarnings("ignore", category=ClimateIndicesWarning)

        # filter all deprecation warnings (including this library's)
        warnings.filterwarnings("ignore", category=DeprecationWarning)

    Attributes:
        deprecated_in: Version where the feature was deprecated (e.g., "2.3.0")
        removal_version: Version where the feature will be removed (e.g., "3.0.0")
        alternative: Recommended replacement feature or approach
        migration_url: URL to migration guide or None for default docs
    """

    def __init__(
        self,
        message: str,
        *,
        deprecated_in: str | None = None,
        removal_version: str | None = None,
        alternative: str | None = None,
        migration_url: str | None = None,
    ) -> None:
        super().__init__(message)
        self.deprecated_in = deprecated_in
        self.removal_version = removal_version
        self.alternative = alternative
        self.migration_url = migration_url


def wrap_value_error(
    exc: Exception,
    *,
    message: str,
    argument_name: str,
    argument_value: str,
    valid_values: str,
) -> NoReturn:
    """Raise an InvalidArgumentError carrying standard argument context, chained to exc.

    Intended for ``except`` blocks that translate a broadcasting/parsing failure
    into the library's argument-validation contract.
    """
    raise InvalidArgumentError(
        message,
        argument_name=argument_name,
        argument_value=argument_value,
        valid_values=valid_values,
    ) from exc


def emit_deprecation_warning(
    *,
    feature: str,
    alternative: str,
    deprecated_in: str,
    removal_version: str,
    migration_url: str | None = None,
    stacklevel: int = 3,
) -> None:
    """Emit a standardized deprecation warning.

    This helper constructs a consistent deprecation message and emits it
    using the ClimateIndicesDeprecationWarning category.

    Args:
        feature: Description of what is deprecated (e.g., "Parameter 'fitdict'")
        alternative: Recommended replacement (e.g., "Use 'distribution_params' instead")
        deprecated_in: Version where deprecation was introduced (e.g., "2.3.0")
        removal_version: Version where feature will be removed (e.g., "3.0.0")
        migration_url: URL to migration guide. If None, uses base docs URL.
            If relative path (no scheme), appends to _MIGRATION_GUIDE_URL_BASE.
        stacklevel: Stack level for warnings.warn (default 3 for typical call depth)
    """
    # construct migration URL
    if migration_url is None:
        url = _MIGRATION_GUIDE_URL_BASE.rstrip("/")
    elif "://" in migration_url:
        # absolute URL
        url = migration_url
    else:
        # relative path
        url = _MIGRATION_GUIDE_URL_BASE.rstrip("/") + "/" + migration_url.lstrip("/")

    # construct message
    message = (
        f"{feature} is deprecated since version {deprecated_in}. "
        f"{alternative}. "
        f"This will be removed in version {removal_version}. "
        f"Migration guide: {url}"
    )

    warnings.warn(
        message,
        ClimateIndicesDeprecationWarning,
        stacklevel=stacklevel,
    )


def alias_deprecated_module(*, old_name: str, canonical: ModuleType) -> None:
    """Warn, then install ``canonical`` under ``old_name`` in ``sys.modules``.

    A deprecated module stub calls this so that the old path and the canonical
    path resolve to one module object. Identity keeps string-based patch targets
    and old pickle records working for the deprecation period.

    Args:
        old_name: The deprecated module path, e.g. ``"climate_indices.indices"``.
        canonical: The module object the old path should resolve to.
    """
    emit_deprecation_warning(
        feature=f"The '{old_name}' module",
        alternative=f"import from '{canonical.__name__}' instead",
        deprecated_in="3.3.0",
        removal_version="4.0.0",
        migration_url="api-changes.html",
        stacklevel=4,
    )
    sys.modules[old_name] = canonical
