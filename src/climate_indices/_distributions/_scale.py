"""The probability-to-output-scale step every standardizing kernel ends on (#1832).

A kernel turns data into a fitted cumulative probability. This module turns that probability into the
requested ``output_scale``, written once. The families differ only in which inverse normal they use, and
that is a flag, not a copy: it names what each family used before this module existed, so no index output
changes.
"""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from typing import Literal

import numpy as np
import scipy.special
import scipy.stats

from climate_indices import _native_backend
from climate_indices.vocabulary import OutputScale

__all__ = ["InverseNormal", "map_non_normal_scale", "to_output_scale"]

#: ``"native"``: the Rust ``norm_ppf`` when the caller's switch, the operand and the floating-point policy
#: allow it, else SciPy's (gamma, beta). ``"scipy"``: SciPy's ``norm.ppf`` (Pearson Type III, log-logistic,
#: gev). ``"ndtri"``: SciPy's ``ndtri``, in place (the empirical rank transform).
InverseNormal = Literal["native", "scipy", "ndtri"]


def map_non_normal_scale(probabilities: np.ndarray, output_scale: OutputScale) -> np.ndarray | None:
    """Map fitted cumulative probabilities to the requested scale.

    Returns None for the default "normal" scale, whose z-scores come from the
    inverse-normal transform, so the caller keeps its own error handling there.
    """
    if output_scale == "probability":
        return probabilities
    if output_scale == "bounded":
        return (2.0 * probabilities) - 1.0
    return None


def to_output_scale(
    probabilities: np.ndarray,
    output_scale: OutputScale,
    *,
    inverse_normal: InverseNormal,
    native: ModuleType | None = None,
    on_error: Callable[[Exception], Exception] | None = None,
) -> np.ndarray:
    """The fitted probabilities on ``output_scale``.

    ``native`` is the calling family's switch on the Rust kernels, ``compute._native``, and only the
    ``"native"`` inverse normal reads it. ``on_error`` turns a failure of SciPy's ``norm.ppf`` into the
    family's own error; without it the failure propagates as it is, and the Rust kernel's never reaches it.
    The ``"ndtri"`` flag works in place on both the normal and the bounded scale, which keeps the empirical
    transform at one input-sized allocation (hourly blocks make it the widest in the pipeline), so its
    ``probabilities`` must be the caller's own temporary.
    """
    if inverse_normal == "ndtri":
        if output_scale == "normal":
            scipy.special.ndtri(probabilities, out=probabilities)
        elif output_scale == "bounded":
            probabilities *= 2.0
            probabilities -= 1.0
        return probabilities

    scaled = map_non_normal_scale(probabilities, output_scale)
    if scaled is not None:
        return scaled

    if inverse_normal == "native" and native is not None and _native_backend.takes(probabilities):
        kernels = _native_backend.kernels(native, "norm_ppf")
        if kernels is not None:
            result: np.ndarray = kernels.norm_ppf(probabilities)
            return result

    try:
        result = scipy.stats.norm.ppf(probabilities)
    except (ValueError, RuntimeError, FloatingPointError) as error:
        if on_error is None:
            raise
        raise on_error(error) from error
    return result
