"""The private table of distribution families (#1832).

A **Distribution Family** is one ``Distribution``'s own math (``CONTEXT.md``). This package holds the
table every surface consults, so that ``compute.FittedDistribution`` stops branching on the family name
and a ``Distribution`` member whose entry builds no fit fails when a fit is built instead of falling through to
the log-logistic transform.

Each entry still calls ``compute``'s kernels, resolvers and validators. They are looked up on ``compute``
when called, not when this module is imported: ``compute`` imports this package, and the tests replace
those names (and ``compute._native``) to instrument a family. ``compute`` reads ``FAMILIES`` while it is
imported, so this module imports ``compute`` last, after ``FAMILIES`` exists, and either one can be
imported first. The family PRs of #1832 move a kernel into its own module here and replace its entry.

SPAI's normal and Student's t location-scale have entries that hold their math and build no fit: they set no
``validate``, ``resolve`` or ``transform``, so ``family`` rejects them and a fit built from either fails.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, NoReturn

import numpy as np

from climate_indices._distributions import (
    beta,
    empirical,
    gamma,
    gev,
    loglogistic,
    normal,
    pearson,
    t_location_scale,
)
from climate_indices.vocabulary import Distribution, OutputScale, Periodicity, ZeroHandling

__all__ = ["FAMILIES", "Family", "family"]

_Parameters = dict[str, np.ndarray]


def _no_fit(*_args: object) -> NoReturn:
    """The ``validate``, ``resolve`` and ``transform`` of a family that holds math but builds no fit."""
    raise ValueError("This distribution family builds no fit")


@dataclass(frozen=True)
class Family:
    """One distribution family's entry in the table.

    ``keys`` are the ``fitting_params`` keys in their canonical order, the boundary masses included. The
    order is today's ``compute._PARAMETER_KEYS`` order: Pearson Type III lists ``prob_zero`` first, and the
    layout of ``suitability``'s xarray output follows it. ``masses`` are the boundary-mass keys among them.

    The normal and Student's t families set none of ``validate``, ``resolve`` and ``transform``.
    ``family`` rejects them, as do all surfaces that build a ``FittedDistribution`` or score candidates.
    SPAI uses their ``fit_columns`` to fit pooled anomalies. ``suitability.pit_uniformity`` accepts
    supplied probabilities from both families without fitting them.
    """

    keys: tuple[str, ...]
    masses: tuple[str, ...]
    #: Reject a partial or mis-shaped supplied parameter set, before any fit.
    validate: Callable[[np.ndarray, dict[str, Any]], None] = _no_fit
    #: Fit or take the parameters from the folded values. A family that keeps its Calibration Period
    #: sample (empirical) returns it as the second item, and a parametric family returns None.
    resolve: Callable[
        [np.ndarray, dict[str, Any], int, int, int, Periodicity], tuple[_Parameters, np.ndarray | None]
    ] = _no_fit
    #: Run the kernel: ``(fitted, values, parameters, sample, output_scale, zero_handling)``.
    transform: Callable[[Any, np.ndarray, _Parameters, np.ndarray | None, OutputScale, ZeroHandling], np.ndarray] = (
        _no_fit
    )
    #: Reject observations outside the family's support before resolution. A family that sets it gets its supplied
    #: set validated first, so the resolver skips that step. Only beta sets it.
    validate_support: Callable[[np.ndarray], None] | None = None
    #: Continuous CDF, inverse CDF, log-density, and usability predicate. A family that ``suitability`` can
    #: score supplies all four (and ``fit_diagnostics`` also uses them where ``supports_diagnostics`` is
    #: True). A family that leaves them unset (empirical) is not a candidate, and
    #: ``suitability`` raises ``ValueError`` for it. Beta sets only the ``cdf`` its transform uses, and it is
    #: not a candidate (ADR-0028).
    cdf: Callable[[np.ndarray, Mapping[str, Any]], np.ndarray] | None = None
    ppf: Callable[[np.ndarray, Mapping[str, Any]], np.ndarray] | None = None
    logpdf: Callable[[np.ndarray, Mapping[str, Any]], np.ndarray] | None = None
    usable: Callable[[Mapping[str, np.ndarray]], np.ndarray] | None = None
    #: The Rust kernel ``cdf`` dispatches to. An installed extension can predate it, and SciPy computes the CDF then.
    #: Only the families of ``compute._check_goodness_of_fit``, which must tell the two apart, set it.
    cdf_kernel: str | None = None
    #: Extra per-sample usability predicate applied to parametric-bootstrap refits (e.g. Thom's fit).
    refit_usable: Callable[[np.ndarray, Mapping[str, np.ndarray]], np.ndarray] | None = None
    #: Fitted mixed-CDF mass of a zero accumulation for ``FitDiagnostics.zero_mass``.
    zero_mass: Callable[[Mapping[str, np.ndarray], np.typing.DTypeLike], np.ndarray] | None = None
    #: Fit the continuous part to every column of a (samples, cells) block, as SPAI pools its anomalies. SPAI's
    #: three families (t location-scale, Pearson Type III, normal) set it, and ``None`` is a family SPAI rejects.
    fit_columns: Callable[[np.ndarray], dict[str, np.ndarray]] | None = None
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
    #: The zero mass ``m = p0 + (1 - p0) F(0)`` includes the fitted mass below zero, so a zero is scored at ``m``
    #: and ``pit_uniformity`` accepts a ``zero_mass`` and a ``trace_mask`` for it (ADR-0015, decision 10).
    fitted_mass_below_zero: bool = False
    #: The transform keeps a masked array as it is, where the other families read a mask as missing.
    keeps_masked: bool = False
    #: The ``distribution`` field of the transform's log events, where it differs from ``Distribution.value``.
    log_label: str | None = None

    @property
    def continuous_parameter_count(self) -> int:
        """Free parameters of the continuous part, excluding boundary masses."""
        return len(self.keys) - len(self.masses)

    @property
    def continuous_keys(self) -> tuple[str, ...]:
        """``keys`` without the boundary masses, in order: the parameters of the continuous part."""
        return tuple(key for key in self.keys if key not in self.masses)

    @property
    def builds_fit(self) -> bool:
        """Whether the entry can build a fit, as opposed to holding only a family's math (SPAI's normal and t)."""
        return self.transform is not _no_fit

    @property
    def has_zero_mass(self) -> bool:
        """Whether this family carries a single lower zero mass ``prob_zero`` (gamma, Pearson Type III)."""
        return self.masses == ("prob_zero",)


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


#: The families, in the order ``compute._PARAMETER_KEYS`` has always listed them.
FAMILIES: dict[Distribution, Family] = {
    Distribution.gamma: Family(
        keys=("alpha", "beta", "prob_zero"),
        masses=("prob_zero",),
        validate=gamma.validate,
        resolve=gamma.resolve,
        transform=gamma.transform,
        cdf=gamma.cdf,
        cdf_kernel="gamma_probabilities",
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
        resolve=pearson.resolve,
        transform=pearson.transform,
        cdf=pearson.cdf,
        cdf_kernel="pearson_cdf",
        ppf=pearson.ppf,
        logpdf=pearson.logpdf,
        usable=pearson.usable,
        zero_mass=pearson.zero_mass,
        fit_columns=pearson.fit_columns,
        fitting_method="l_moments",
        supports_diagnostics=True,
        has_fallback=True,
        fitted_mass_below_zero=True,
        keeps_masked=True,
        log_label="pearson3",
    ),
    Distribution.loglogistic: Family(
        keys=("loc", "scale", "shape"),
        masses=(),
        validate=_validate_complete_set(("loc", "scale", "shape"), "log-logistic"),
        resolve=loglogistic.resolve,
        transform=loglogistic.transform,
        cdf=loglogistic.cdf,
        ppf=loglogistic.ppf,
        logpdf=loglogistic.logpdf,
        usable=loglogistic.usable,
        fitting_method="l_moments",
    ),
    Distribution.gev: Family(
        keys=("loc", "scale", "shape"),
        masses=(),
        validate=_validate_complete_set(("loc", "scale", "shape"), "gev"),
        resolve=gev.resolve,
        transform=gev.transform,
        cdf=gev.cdf,
        ppf=gev.ppf,
        logpdf=gev.logpdf,
        usable=gev.usable,
        fitting_method="l_moments",
    ),
    Distribution.beta: Family(
        keys=("alpha", "beta", "prob_zero", "prob_one"),
        masses=("prob_zero", "prob_one"),
        validate=beta.validate,
        resolve=beta.resolve,
        transform=beta.transform,
        validate_support=beta.validate_support,
        cdf=beta.cdf,
        shapes_broadcast=True,
    ),
    Distribution.empirical: Family(
        keys=(),
        masses=(),
        validate=empirical.validate,
        resolve=empirical.resolve,
        transform=empirical.transform,
        keeps_sample=True,
    ),
    # SPAI's two other families hold their math only, and build no fit
    Distribution.t_location_scale: Family(
        keys=("df", "loc", "scale"),
        masses=(),
        cdf=t_location_scale.cdf,
        logpdf=t_location_scale.logpdf,
        fit_columns=t_location_scale.fit_columns,
    ),
    Distribution.normal: Family(
        keys=("loc", "scale"),
        masses=(),
        cdf=normal.cdf,
        logpdf=normal.logpdf,
        fit_columns=normal.fit_columns,
    ),
}


def family(distribution: object) -> Family:
    """The table entry of ``distribution``.

    :raises ValueError: if it is not a ``Distribution`` member whose entry builds a fit. SPAI's
        ``t_location_scale`` and ``normal`` have entries that hold only their math, and an unhashable or
        non-member input has none.
    """
    entry = FAMILIES.get(distribution) if isinstance(distribution, Distribution) else None
    if entry is None or not entry.builds_fit:
        raise ValueError(f"Unsupported distribution: {distribution}")
    return entry


from climate_indices import compute  # noqa: E402  last: compute reads FAMILIES while it is imported
