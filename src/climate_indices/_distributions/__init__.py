"""The private table of distribution families (#1832).

A **Distribution Family** is one ``Distribution``'s own math (``CONTEXT.md``). This package holds the
table every surface consults, so that ``compute.FittedDistribution`` stops branching on the family name
and a ``Distribution`` member with no entry fails when a fit is built instead of falling through to the
log-logistic transform.

Each entry still calls ``compute``'s kernels, resolvers and validators. They are looked up on ``compute``
when called, not when this module is imported: ``compute`` imports this package, and the tests replace
those names (and ``compute._native``) to instrument a family. ``compute`` reads ``FAMILIES`` while it is
imported, so this module imports ``compute`` last, after ``FAMILIES`` exists, and either one can be
imported first. The family PRs of #1832 move a kernel into its own module here and replace its entry.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.special
import scipy.stats

from climate_indices.vocabulary import Distribution, OutputScale, Periodicity, ZeroHandling

__all__ = ["FAMILIES", "Family", "family"]

_Parameters = dict[str, np.ndarray]


@dataclass(frozen=True)
class Family:
    """One distribution family's entry in the table.

    ``keys`` are the ``fitting_params`` keys in their canonical order, the boundary masses included. The
    order is today's ``compute._PARAMETER_KEYS`` order: Pearson Type III lists ``prob_zero`` first, and the
    layout of ``suitability``'s xarray output follows it. ``masses`` are the boundary-mass keys among them.
    """

    keys: tuple[str, ...]
    masses: tuple[str, ...]
    #: Reject a partial or mis-shaped supplied parameter set, before any fit.
    validate: Callable[[np.ndarray, dict[str, Any]], None]
    #: Fit or take the parameters from the folded values. A family that keeps its Calibration Period
    #: sample (empirical) returns it as the second item, and a parametric family returns None.
    resolve: Callable[[np.ndarray, dict[str, Any], int, int, int, Periodicity], tuple[_Parameters, np.ndarray | None]]
    #: Run the kernel: ``(fitted, values, parameters, sample, output_scale, zero_handling)``.
    transform: Callable[[Any, np.ndarray, _Parameters, np.ndarray | None, OutputScale, ZeroHandling], np.ndarray]
    #: The continuous CDF at one series' sample for scalar parameters, and the mask of usable fitted
    #: parameters. Set only where ``fit_diagnostics`` supports the family. They are today's diagnostics
    #: CDF and predicate, so the K-S statistics keep their bits until the family's own PR.
    cdf: Callable[[np.ndarray, dict[str, float]], np.ndarray] | None = None
    usable: Callable[[_Parameters], np.ndarray] | None = None
    #: Gamma and beta shapes broadcast against the block; every other parameter must match its cells.
    shapes_broadcast: bool = False
    #: The fit is the Calibration Period sample, with no parameters.
    keeps_sample: bool = False
    #: A transform returns an all-missing input before checking the fit's cells (gamma's historical order).
    early_missing_return: bool = False


def _validate_shape_parameters(values: np.ndarray, params: dict[str, Any]) -> None:
    """Gamma and beta: the zero mass alone, then the shape pair as one broadcast pair.

    A stray ``prob_one`` on a gamma fit stays ignored rather than newly rejected (``api-changes.md``).
    """
    supplied_prob_zero = params.get("prob_zero")
    if supplied_prob_zero is not None:
        compute._validate_probability_mass(values, supplied_prob_zero, "prob_zero")
    alphas, betas = params.get("alpha"), params.get("beta")
    if alphas is not None or betas is not None:
        compute._validate_broadcastable_parameters(values.shape, (("alpha", alphas), ("beta", betas)))


def _validate_beta(values: np.ndarray, params: dict[str, Any]) -> None:
    _validate_shape_parameters(values, params)
    compute._validate_beta_parameters(values, params)


def _validate_complete_set(keys: tuple[str, ...], label: str) -> Callable[[np.ndarray, dict[str, Any]], None]:
    """Pearson, log-logistic and gev: none or all of the keys, each matching the block's cells."""

    def validate(values: np.ndarray, params: dict[str, Any]) -> None:
        supplied = [params.get(key) for key in keys]
        if any(parameter is None for parameter in supplied) and not all(parameter is None for parameter in supplied):
            raise ValueError(
                f"At least one but not all of the {label} fitting parameters are specified -- "
                "either none or all of these must be specified"
            )
        if not all(parameter is None for parameter in supplied):
            compute._validate_pearson_parameter_cells(values, tuple(zip(keys, supplied, strict=True)))

    return validate


def _validate_empirical(_values: np.ndarray, params: dict[str, Any]) -> None:
    compute._validate_empirical_fitting_params(Distribution.empirical, params)


def _resolve_gamma(
    values: np.ndarray, params: dict[str, Any], start: int, first: int, last: int, periodicity: Periodicity
) -> tuple[_Parameters, np.ndarray | None]:
    return compute._resolve_gamma_parameters(values, params, start, first, last, periodicity), None


def _resolve_pearson(
    values: np.ndarray, params: dict[str, Any], start: int, first: int, last: int, periodicity: Periodicity
) -> tuple[_Parameters, np.ndarray | None]:
    return compute._resolve_pearson_parameters(values, params, start, first, last, periodicity), None


def _resolve_beta(
    values: np.ndarray, params: dict[str, Any], start: int, first: int, last: int, periodicity: Periodicity
) -> tuple[_Parameters, np.ndarray | None]:
    return compute._resolve_beta_parameters(values, params, start, first, last, periodicity), None


def _resolve_location_scale_shape(
    kind: str,
) -> Callable[[np.ndarray, dict[str, Any], int, int, int, Periodicity], tuple[_Parameters, np.ndarray | None]]:
    def resolve(
        values: np.ndarray, params: dict[str, Any], start: int, first: int, last: int, periodicity: Periodicity
    ) -> tuple[_Parameters, np.ndarray | None]:
        parameters = compute._resolve_location_scale_shape_parameters(
            kind, values, params, start, first, last, periodicity
        )
        return parameters, None

    return resolve


def _resolve_empirical(
    values: np.ndarray, _params: dict[str, Any], start: int, first: int, last: int, periodicity: Periodicity
) -> tuple[_Parameters, np.ndarray | None]:
    calibration_values, _, _ = compute._calibration_block(values, start, first, last, periodicity)
    return {}, calibration_values


def _transform_gamma(
    _fitted: Any,
    values: np.ndarray,
    p: _Parameters,
    _sample: np.ndarray | None,
    output_scale: OutputScale,
    zero_handling: ZeroHandling,
) -> np.ndarray:
    return compute._gamma_fit(values, p["alpha"], p["beta"], p["prob_zero"], output_scale, zero_handling)


def _transform_pearson(
    _fitted: Any,
    values: np.ndarray,
    p: _Parameters,
    _sample: np.ndarray | None,
    output_scale: OutputScale,
    zero_handling: ZeroHandling,
) -> np.ndarray:
    return compute._pearson_fit(values, p["prob_zero"], p["skew"], p["loc"], p["scale"], output_scale, zero_handling)


def _transform_beta(
    _fitted: Any,
    values: np.ndarray,
    p: _Parameters,
    _sample: np.ndarray | None,
    output_scale: OutputScale,
    zero_handling: ZeroHandling,
) -> np.ndarray:
    return compute._beta_fit(values, p["alpha"], p["beta"], p["prob_zero"], p["prob_one"], output_scale, zero_handling)


def _transform_loglogistic(
    _fitted: Any,
    values: np.ndarray,
    p: _Parameters,
    _sample: np.ndarray | None,
    output_scale: OutputScale,
    _zero_handling: ZeroHandling,
) -> np.ndarray:
    return compute._loglogistic_fit(values, p["loc"], p["scale"], p["shape"], output_scale)


def _transform_gev(
    _fitted: Any,
    values: np.ndarray,
    p: _Parameters,
    _sample: np.ndarray | None,
    output_scale: OutputScale,
    _zero_handling: ZeroHandling,
) -> np.ndarray:
    return compute._gev_fit(values, p["loc"], p["scale"], p["shape"], output_scale)


def _transform_empirical(
    fitted: Any,
    values: np.ndarray,
    _p: _Parameters,
    sample: np.ndarray | None,
    output_scale: OutputScale,
    _zero_handling: ZeroHandling,
) -> np.ndarray:
    if sample is None:
        raise ValueError("An empirical fit requires a Calibration Period sample")
    return compute._empirical_fit(
        values, sample, output_scale, pool_window_days=fitted.pool_window_days, scale=fitted.scale
    )


def _gamma_cdf(sample: np.ndarray, p: dict[str, float]) -> np.ndarray:
    return scipy.special.gammainc(p["alpha"], sample.astype(float) / p["beta"])


def _gamma_usable(p: _Parameters) -> np.ndarray:
    alphas, betas = p["alpha"], p["beta"]
    return np.isfinite(alphas) & np.isfinite(betas) & (alphas > 0) & (betas > 0)


def _pearson_cdf(sample: np.ndarray, p: dict[str, float]) -> np.ndarray:
    return scipy.stats.pearson3.cdf(sample, p["skew"], loc=p["loc"], scale=p["scale"])


def _pearson_usable(p: _Parameters) -> np.ndarray:
    locs, scales, skews = p["loc"], p["scale"], p["skew"]
    usable = ~((locs == 0) & (scales == 0) & (skews == 0))
    usable &= np.isfinite(locs) & np.isfinite(scales) & np.isfinite(skews) & (scales > 0)
    return usable


#: The families, in the order ``compute._PARAMETER_KEYS`` has always listed them.
FAMILIES: dict[Distribution, Family] = {
    Distribution.gamma: Family(
        keys=("alpha", "beta", "prob_zero"),
        masses=("prob_zero",),
        validate=_validate_shape_parameters,
        resolve=_resolve_gamma,
        transform=_transform_gamma,
        cdf=_gamma_cdf,
        usable=_gamma_usable,
        shapes_broadcast=True,
        early_missing_return=True,
    ),
    Distribution.pearson: Family(
        keys=("prob_zero", "loc", "scale", "skew"),
        masses=("prob_zero",),
        validate=_validate_complete_set(("prob_zero", "loc", "scale", "skew"), "Pearson Type III"),
        resolve=_resolve_pearson,
        transform=_transform_pearson,
        cdf=_pearson_cdf,
        usable=_pearson_usable,
    ),
    Distribution.loglogistic: Family(
        keys=("loc", "scale", "shape"),
        masses=(),
        validate=_validate_complete_set(("loc", "scale", "shape"), "log-logistic"),
        resolve=_resolve_location_scale_shape("loglogistic"),
        transform=_transform_loglogistic,
    ),
    Distribution.gev: Family(
        keys=("loc", "scale", "shape"),
        masses=(),
        validate=_validate_complete_set(("loc", "scale", "shape"), "gev"),
        resolve=_resolve_location_scale_shape("gev"),
        transform=_transform_gev,
    ),
    Distribution.beta: Family(
        keys=("alpha", "beta", "prob_zero", "prob_one"),
        masses=("prob_zero", "prob_one"),
        validate=_validate_beta,
        resolve=_resolve_beta,
        transform=_transform_beta,
        shapes_broadcast=True,
    ),
    Distribution.empirical: Family(
        keys=(),
        masses=(),
        validate=_validate_empirical,
        resolve=_resolve_empirical,
        transform=_transform_empirical,
        keeps_sample=True,
    ),
}


def family(distribution: object) -> Family:
    """The table entry of ``distribution``.

    :raises ValueError: if it is not a ``Distribution`` member with an entry. SPAI's ``t_location_scale`` and
        ``normal`` have none, and neither has an unhashable or non-member input.
    """
    entry = FAMILIES.get(distribution) if isinstance(distribution, Distribution) else None
    if entry is None:
        raise ValueError(f"Unsupported distribution: {distribution}")
    return entry


from climate_indices import compute  # noqa: E402  last: compute reads FAMILIES while it is imported
