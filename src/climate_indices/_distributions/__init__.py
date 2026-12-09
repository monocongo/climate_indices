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

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.stats

from climate_indices._distributions import gamma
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
    #: Continuous CDF, inverse CDF, log-density, and usability predicate. Migrated families supply all
    #: four for ``suitability`` (and ``fit_diagnostics`` where ``supports_diagnostics`` is True); unmigrated
    #: diagnostics families keep their legacy ``cdf``/``usable`` until their own PR.
    cdf: Callable[[np.ndarray, Mapping[str, Any]], np.ndarray] | None = None
    ppf: Callable[[np.ndarray, Mapping[str, Any]], np.ndarray] | None = None
    logpdf: Callable[[np.ndarray, Mapping[str, Any]], np.ndarray] | None = None
    usable: Callable[[Mapping[str, np.ndarray]], np.ndarray] | None = None
    #: Extra per-sample usability predicate applied to parametric-bootstrap refits (e.g. Thom's fit).
    refit_usable: Callable[[np.ndarray, Mapping[str, np.ndarray]], np.ndarray] | None = None
    #: Fitted mixed-CDF mass of a zero accumulation for ``FitDiagnostics.zero_mass``.
    zero_mass: Callable[[Mapping[str, np.ndarray], np.typing.DTypeLike], np.ndarray] | None = None
    #: Estimator label recorded by ``suitability`` provenance.
    fitting_method: str | None = None
    #: Whether ``compute.fit_diagnostics`` and ``FittedDistribution.diagnostics`` accept this family.
    supports_diagnostics: bool = False
    #: Whether ``fit_and_standardize`` / ``fit_diagnostics`` may fall back from this family to gamma.
    has_fallback: bool = False
    #: Gamma and beta shapes broadcast against the block; every other parameter must match its cells.
    shapes_broadcast: bool = False
    #: The fit is the Calibration Period sample, with no parameters.
    keeps_sample: bool = False
    #: A transform returns an all-missing input before checking the fit's cells (gamma's historical order).
    early_missing_return: bool = False
    #: Continuous support is strictly positive (governs bootstrap lattice rounding at <= 0).
    positive_support: bool = False
    #: An all-zero step (p0 == 1) is scored at probability 0 in the transform (governs PIT placement).
    clamps_all_zero_to_zero: bool = False

    @property
    def continuous_parameter_count(self) -> int:
        """Free parameters of the continuous part, excluding boundary masses."""
        return len(self.keys) - len(self.masses)

    @property
    def has_zero_mass(self) -> bool:
        """Whether this family carries a single lower zero mass ``prob_zero`` (gamma, Pearson Type III)."""
        return self.masses == ("prob_zero",)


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


def _pearson_cdf(sample: np.ndarray, p: Mapping[str, Any]) -> np.ndarray:
    return scipy.stats.pearson3.cdf(sample, p["skew"], loc=p["loc"], scale=p["scale"])


def _pearson_usable(p: Mapping[str, np.ndarray]) -> np.ndarray:
    locs, scales, skews = p["loc"], p["scale"], p["skew"]
    usable = ~((locs == 0) & (scales == 0) & (skews == 0))
    usable &= np.isfinite(locs) & np.isfinite(scales) & np.isfinite(skews) & (scales > 0)
    return usable


#: The families, in the order ``compute._PARAMETER_KEYS`` has always listed them.
FAMILIES: dict[Distribution, Family] = {
    Distribution.gamma: Family(
        keys=("alpha", "beta", "prob_zero"),
        masses=("prob_zero",),
        validate=gamma.validate,
        resolve=gamma.resolve,
        transform=gamma.transform,
        cdf=gamma.cdf,
        ppf=gamma.ppf,
        logpdf=gamma.logpdf,
        usable=gamma.usable,
        refit_usable=gamma.refit_usable,
        zero_mass=gamma.zero_mass,
        fitting_method="thom_mle_approximation",
        supports_diagnostics=True,
        shapes_broadcast=True,
        early_missing_return=True,
        positive_support=True,
        clamps_all_zero_to_zero=True,
    ),
    Distribution.pearson: Family(
        keys=("prob_zero", "loc", "scale", "skew"),
        masses=("prob_zero",),
        validate=_validate_complete_set(("prob_zero", "loc", "scale", "skew"), "Pearson Type III"),
        resolve=_resolve_pearson,
        transform=_transform_pearson,
        cdf=_pearson_cdf,
        usable=_pearson_usable,
        supports_diagnostics=True,
        has_fallback=True,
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
