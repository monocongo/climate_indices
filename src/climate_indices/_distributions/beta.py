"""The beta distribution family (#1832).

Owns the strict-interior method-of-moments fit, the supplied-set validation and resolution, the transform and the
continuous CDF, and their native Rust dispatch and gates. The two boundary masses ``prob_zero`` and ``prob_one``
carry the exact 0s and 1s, so the shape parameters describe the interior only. There is no fall back to another
family. The Rust kernels (#1432) fit the shapes and evaluate the CDF with the crate's Cephes ``incbet``, where SciPy
evaluates Boost's ``ibeta``; they agree to ``rtol = atol = 1e-10``, even after the inverse normal and the index's
clip, for both shapes from :data:`NATIVE_SHAPE_FLOOR` to :data:`NATIVE_SHAPE_LIMIT`, and a block with a shape outside
that range keeps SciPy's CDF. Normal scores also use SciPy's CDF in the tails of the mixed probability.
The masses are mixed in Python (``_mixture``), and the inverse normal is the Rust ``norm_ppf`` through
``_scale.to_output_scale``. ``beta`` is not a ``suitability`` candidate (ADR-0028), so it supplies only the ``cdf``
its transform uses. ``compute.beta_parameters`` keeps the logging, the warnings and the support check and
delegates the fit to :func:`fit_parameters`, and ``compute.transform_fitted_beta`` remains a thin public wrapper.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import scipy.stats

from climate_indices import _native_backend
from climate_indices._calibration_period import FIT_POLICY, resolve_calibration_period
from climate_indices._distributions import gamma
from climate_indices._distributions._mixture import missing_where_zero_mass_undefined, mix, place_zeros
from climate_indices._distributions._scale import to_output_scale
from climate_indices.exceptions import DistributionFittingError
from climate_indices.vocabulary import OutputScale, Periodicity, ZeroHandling

__all__ = [
    "NATIVE_SHAPE_FLOOR",
    "NATIVE_SHAPE_LIMIT",
    "cdf",
    "fit_parameters",
    "resolve",
    "transform",
    "validate",
    "validate_support",
]

_Parameters = dict[str, np.ndarray]

#: The largest shape the Rust CDF takes. Its Cephes arithmetic differs from SciPy's Boost ``ibeta`` by an amount that
#: grows with the shape: after the inverse normal and the +-3.09 clip, 3.7e-11 at most from 0.05 to 1000 and 2e-8 at 1e6
#: (``crates/climate-indices/NUMERICS.md``, *Beta CDF*). A block with a larger shape keeps SciPy's CDF.
NATIVE_SHAPE_LIMIT = 1000.0

#: The smallest shape the Rust CDF takes, the lower edge of every probe grid behind the contract. Below it the contract
#: is unmeasured rather than known to fail: a quantile scan finds nothing outside 1e-10 down to a shape of 1e-3, but the
#: continued fraction needs 6,549 terms at (1000, 1e-3), where the crate stops at 5,000, and the CDF is 9.4e-8 off at
#: (1000, 1e-4). A block with a smaller shape, zero or negative included, keeps SciPy's CDF.
NATIVE_SHAPE_FLOOR = 0.05

_as_columns = _native_backend.as_columns
_per_column = _native_backend.per_column


def _native_parameters(calibration_values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """The Rust fit, shaped (time_steps, ``*cells``) like the NumPy block it mirrors, or None.

    Only a C-ordered block is dispatched: NumPy reduces any other layout in another order, and a constant step's
    variance is rounding noise, so that order decides whether the step has a fit at all.
    """
    from climate_indices import compute

    if not compute._native_float64(calibration_values) or not calibration_values.flags.c_contiguous:
        return None
    native = _native_backend.kernels(compute._native, "beta_parameters")
    if native is None:
        return None
    fitted = native.beta_parameters(_as_columns(calibration_values))
    step_shape = calibration_values.shape[1:]
    alphas, betas, probabilities_of_zero, probabilities_of_one = (array.reshape(step_shape) for array in fitted)
    return alphas, betas, probabilities_of_zero, probabilities_of_one


def _native_cdf(values: np.ndarray, alphas: np.ndarray, betas: np.ndarray) -> np.ndarray | None:
    """The Rust beta CDF clipped onto [0, 1], or None where SciPy runs."""
    from climate_indices import compute

    if values.ndim < 2 or not compute._native_float64(values):
        return None
    alpha_columns = _per_column(alphas, values)
    beta_columns = _per_column(betas, values)
    if alpha_columns is None or beta_columns is None:
        return None
    # NaN compares False both ways, so a missing shape does not decline the block
    for shapes in (alpha_columns, beta_columns):
        if np.any(shapes > NATIVE_SHAPE_LIMIT) or np.any(shapes < NATIVE_SHAPE_FLOOR):
            return None
    native = _native_backend.kernels(compute._native, "beta_cdf")
    if native is None:
        return None
    probabilities: np.ndarray = native.beta_cdf(_as_columns(values), alpha_columns, beta_columns)
    return probabilities.reshape(values.shape)


def _native_plain_cdf(values: np.ndarray, operands: tuple[Any, Any]) -> np.ndarray | None:
    """The kernel's CDF of a plain float64 ``values`` shaped like ``values``, or None where SciPy must run.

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


def fit_parameters(calibration_values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit the two shapes and the two boundary masses of every calendar step of ``calibration_values``.

    The masses are the fraction of each step's non-missing values equal to 0 and to 1. The shapes come from the
    method of moments over the strict interior, and a step with fewer than two interior values, or with moments
    that give a non-positive shape, reports NaN for both. The Rust fit takes only a C-ordered block and gives the same
    four arrays as the NumPy fit, bit for bit; a Fortran-ordered or transposed block keeps the NumPy fit.
    :return: ``(alphas, betas, prob_zero, prob_one)``.
    """
    from climate_indices import compute

    native_fit = _native_parameters(calibration_values)
    if native_fit is not None:
        return native_fit

    probabilities_of_zero = compute._calibration_probability_of(calibration_values, 0.0)
    probabilities_of_one = compute._calibration_probability_of(calibration_values, 1.0)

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
    return alphas, betas, probabilities_of_zero, probabilities_of_one


def validate(values: np.ndarray, params: dict[str, Any]) -> None:
    """Reject invalid beta shape values, upper boundary masses, or total boundary mass.

    The zero mass and the broadcastable shape pair are gamma's checks, and run first.
    """
    from climate_indices import compute

    gamma.validate(values, params)
    for name in ("alpha", "beta"):
        parameter = params.get(name)
        if parameter is not None:
            shape = np.asarray(parameter, dtype=float)
            if np.any(~np.isnan(shape) & (~np.isfinite(shape) | (shape <= 0.0))):
                raise ValueError(f"Beta fitting parameter '{name}' must be finite and positive, or NaN")
    supplied_one = params.get("prob_one")
    if supplied_one is not None:
        compute._validate_probability_mass(values, supplied_one, "prob_one")
    supplied_prob_zero = params.get("prob_zero")
    if supplied_prob_zero is not None and supplied_one is not None:
        # A partially supplied pair is checked after the resolver fits the other mass.
        if np.any(_total_boundary_mass(values, supplied_prob_zero, supplied_one) > 1.0):
            raise ValueError(
                "Fitting parameters 'prob_zero' and 'prob_one' must not sum above 1, because the "
                "interior values carry the remaining probability"
            )


def _total_boundary_mass(values: np.ndarray, probabilities_of_zero: Any, probabilities_of_one: Any) -> np.ndarray:
    """Sum the two masses on the block's own axes, so the check reads the pair the transform mixes."""
    from climate_indices import compute

    # a period-only mass lands on the period axis, not on a trailing cell axis, exactly as
    # _broadcast_parameters places it before the transform. Summing the supplied arrays
    # directly aligns a (periods,)-shaped mass with the cells once the other mass carries
    # a cell axis, so a pair above 1 would pass the check and invert the transform. Two
    # period-only masses already sum on the period axis, so only a mixed pair is aligned.
    masses = {
        "prob_zero": np.asarray(probabilities_of_zero, dtype=float),
        "prob_one": np.asarray(probabilities_of_one, dtype=float),
    }
    if values.ndim > 2 and (masses["prob_zero"].ndim == 1) != (masses["prob_one"].ndim == 1):
        masses = compute._broadcast_parameters(values, masses)
    total: np.ndarray = masses["prob_zero"] + masses["prob_one"]
    return total


def validate_support(values: np.ndarray) -> None:
    """Reject an observation outside [0, 1] beyond the rounding tolerance; ``compute`` owns the check and its limit."""
    from climate_indices import compute

    compute._validate_beta_support(values)


def resolve(
    values: np.ndarray,
    params: dict[str, Any],
    data_start_year: int,
    calibration_start_year: int,
    calibration_end_year: int,
    periodicity: Periodicity,
) -> tuple[_Parameters, np.ndarray | None]:
    """Fit or take the beta shape parameters, resolving both boundary masses."""
    from climate_indices import compute

    # a mask is a missing marker, as the beta transform treats it
    if np.ma.isMaskedArray(values):
        values = np.ma.filled(values.astype(float), np.nan)
    keys = compute._PARAMETER_KEYS["beta"]
    parameters: dict[str, Any] = {key: params.get(key) for key in keys}

    # a missing shape parameter needs the fit, which reports both masses as well, so one
    # fit fills every parameter the caller left out. A missing mass alone is counted
    # directly: a fit for the shapes the caller already supplied would be discarded, and
    # it would emit calibration-quality warnings for a fit nobody asked for. The count
    # warns only when the record does not cover the requested period.
    if parameters["alpha"] is None or parameters["beta"] is None:
        fitted = compute.beta_parameters(
            values, data_start_year, calibration_start_year, calibration_end_year, periodicity
        )
        for name, parameter in zip(keys, fitted, strict=True):
            if parameters[name] is None:
                parameters[name] = parameter
    elif parameters["prob_zero"] is None or parameters["prob_one"] is None:
        period = resolve_calibration_period(
            data_start_year, values.shape[0], calibration_start_year, calibration_end_year, policy=FIT_POLICY
        )
        compute._warn_if_calibration_clamped(
            (period.start_year, period.end_year),
            (calibration_start_year, calibration_end_year),
            usage="each missing boundary mass was counted over",
        )
        calibration_values = values[period.rows, ...]
        if parameters["prob_zero"] is None:
            parameters["prob_zero"] = compute._calibration_probability_of(calibration_values, 0.0)
        if parameters["prob_one"] is None:
            parameters["prob_one"] = compute._calibration_probability_of(calibration_values, 1.0)

    # the interior values carry the rest of the probability, so a resolved mass pair
    # summing above 1 inverts the transform. A caller supplying only one mass reaches
    # this check here rather than in validate_supplied, which sees the pair unresolved.
    if np.any(_total_boundary_mass(values, parameters["prob_zero"], parameters["prob_one"]) > 1.0):
        raise ValueError(
            "Fitting parameters 'prob_zero' and 'prob_one' must not sum above 1, because the "
            "interior values carry the remaining probability"
        )

    return parameters, None


def _python_cdf(values: np.ndarray, alphas: np.ndarray, betas: np.ndarray) -> np.ndarray:
    """SciPy's beta CDF; a value outside the support is clipped onto it first."""
    result: np.ndarray = scipy.stats.beta.cdf(np.clip(values, 0.0, 1.0), a=alphas, b=betas)
    return result


def cdf(
    values: np.ndarray,
    parameters: Mapping[str, Any],
    *,
    normal_masses: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Continuous beta CDF over [0, 1], using the Rust kernel when the native gate allows.

    A value outside the support is clipped onto it first. The kernel takes a block only under the all-ignore NumPy
    error policy, so the default policy goes straight to SciPy without building the arrays the kernel would need.
    For normal scores, ``normal_masses`` supplies the effective boundary masses for the tail check.
    """
    alphas, betas = parameters["alpha"], parameters["beta"]
    if _native_backend.policy_allows() and _native_backend.plain_float64(values):
        native = _native_plain_cdf(values, (alphas, betas))
        if native is not None:
            if normal_masses is not None:
                # The inverse normal amplifies CDF error in the tails, including any difference in saturation.
                mixed = mix(normal_masses[0], native, normal_masses[1])
                tails = ((mixed <= 0.01) | (mixed >= 0.99)) & (values > 0.0) & (values < 1.0)
                if np.any(tails):
                    native[tails] = _python_cdf(
                        values[tails],
                        np.broadcast_to(alphas, values.shape)[tails],
                        np.broadcast_to(betas, values.shape)[tails],
                    )
            return native
    return _python_cdf(values, alphas, betas)


def transform(
    _fitted: Any,
    values: np.ndarray,
    parameters: _Parameters,
    _sample: np.ndarray | None,
    output_scale: OutputScale,
    zero_handling: ZeroHandling,
) -> np.ndarray:
    """Apply the beta CDF, both boundary masses, and requested output scale."""
    from climate_indices import compute

    alphas = parameters["alpha"]
    betas = parameters["beta"]
    probabilities_of_zero = parameters["prob_zero"]
    probabilities_of_one = parameters["prob_one"]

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
        normal_masses = (effective_zero, effective_one) if output_scale == "normal" else None
        interior_probabilities = cdf(values, parameters, normal_masses=normal_masses)
    except (ValueError, RuntimeError, FloatingPointError) as e:
        raise DistributionFittingError(
            f"Beta distribution CDF computation failed: {e}",
            distribution_name="beta",
            input_shape=values.shape,
            parameters={
                "alphas": compute._summarize_array(alphas, "alphas"),
                "betas": compute._summarize_array(betas, "betas"),
                "values": compute._summarize_array(values, "values"),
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

    probabilities = mix(effective_zero, interior_probabilities, effective_one)

    # the fitted probability is the result on the probability and bounded scales; on the normal
    # scale it is the value at which a normal distribution's quantile function reaches it
    scaled = to_output_scale(
        probabilities,
        output_scale,
        inverse_normal="native",
        native=compute._native,
        on_error=compute._ppf_failure(
            "beta",
            "beta",
            probabilities,
            {"alphas": alphas, "betas": betas},
            "Check that the series lies within [0, 1] and that the shape parameters are positive",
        ),
    )
    scaled = place_zeros(scaled, zero_mask, effective_zero, zero_handling, output_scale)
    scaled = place_zeros(scaled, one_mask, effective_one, zero_handling, output_scale, upper=True)
    scaled = missing_where_zero_mass_undefined(scaled, zero_mask, undefined_zero_mass)
    scaled = missing_where_zero_mass_undefined(scaled, one_mask, undefined_one_mass)
    return scaled
