"""The boundary-mass wrapper of the distribution families (#1832).

A **Boundary Mass** is probability held by an exact boundary value: the Probability of Zero (gamma, Pearson
Type III, beta) and the probability of one (beta). A family fits its continuous part to the values between
the boundaries, and this module mixes the masses back in as ``p0 + (1 - p0 - p1) F(x)`` and places a boundary
value inside its mass for the chosen ``zero_handling`` (ADR-0015, ADR-0024). It does the arithmetic and the
placement only: each family keeps its own guards and masks.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import scipy.stats

from climate_indices._distributions._scale import map_non_normal_scale
from climate_indices.vocabulary import OutputScale, ZeroHandling

__all__ = ["mix", "missing_where_zero_mass_undefined", "place_zeros", "with_finite_masses"]


def mix(p0: np.ndarray, cdf: np.ndarray, p1: np.ndarray | None = None) -> np.ndarray:
    """The mixed CDF ``p0 + (1 - p0 - p1) F(x)`` of a continuous CDF ``F`` and its boundary masses.

    ``p1`` is the mass at the upper boundary, given only by beta. It must stay absent rather than become a
    zero scalar, since a float64 scalar would promote a float32 result. The expression and its order are
    the ones every family has always used, so each result is bit-identical to its own copy.
    """
    if p1 is None:
        result: np.ndarray = p0 + (1.0 - p0) * cdf
    else:
        result = p0 + (1.0 - p0 - p1) * cdf
    return result


def place_zeros(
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
    zero_scores = map_non_normal_scale(position, output_scale)
    if zero_scores is None and zero_handling == "center_of_mass":
        zero_scores = scipy.stats.norm.ppf(position)
    elif zero_scores is None:
        tail_scores = -scipy.stats.norm.pdf(scipy.stats.norm.ppf(safe_probabilities)) / safe_probabilities
        zero_scores = -tail_scores if upper else tail_scores

    placed: np.ndarray = np.where(zero_mask & movable, zero_scores, fitted_values)
    return placed


def missing_where_zero_mass_undefined(
    transformed: np.ndarray, placement_mask: np.ndarray, undefined_zero_mass: np.ndarray
) -> np.ndarray:
    """Make the zeros of a step with no defined zero mass NaN (ADR-0015, decision 4)."""
    if not np.any(undefined_zero_mass):
        return transformed
    marked: np.ndarray = np.where(placement_mask & undefined_zero_mass, np.nan, transformed)
    return marked


def with_finite_masses(
    usable: Callable[[Mapping[str, np.ndarray]], np.ndarray],
    masses: tuple[str, ...],
) -> Callable[[Mapping[str, np.ndarray]], np.ndarray]:
    """Require every boundary mass in ``masses`` to be finite alongside the continuous fit."""

    def wrapped(parameters: Mapping[str, np.ndarray]) -> np.ndarray:
        ok = usable(parameters)
        for key in masses:
            if key in parameters:
                ok = ok & np.isfinite(parameters[key])
        result: np.ndarray = ok
        return result

    return wrapped
