"""Sample L-moments and L-moment parameter estimates for the GLO, GEV and Pearson III distributions.

Left-censored (partial) sample L-moments, GEV, GLO and Pearson III fits to left-censored
samples, and zero-inflated mixtures of the three are included.

Provenance: a clean-room implementation of the equations in J. R. M. Hosking and
J. R. Wallis, *Regional Frequency Analysis: An Approach Based on L-Moments*
(Cambridge University Press, 1997), Appendix A, in the sections on the
generalized logistic, generalized extreme-value and Pearson type III
distributions. No GPL source was consulted.

:func:`samlmu_censored` uses the partial probability-weighted moments that Q. J.
Wang defined in "Estimation of the GEV distribution from censored samples by
method of partial probability weighted moments", *Journal of Hydrology* 120
(1990) 103-114. :func:`fit_censored` matches those moments of the excess over the
threshold to their population values, with the share of censored observations as the
censoring probability; its equations are derived here from that definition, those of
Pearson III by numerical integration over its gamma variate. The
zero-inflated distribution ``H(x) = p0 + (1 - p0) F(x)``, with ``p0`` the probability
of zero and ``F`` fitted to the positive values, is the mixture of H. C. S. Thom,
*Some Methods of Climatological Analysis* (WMO Technical Note 81, 1966), applied to
drought indices by J. H. Stagge, L. M. Tallaksen, L. Gudmundsson, A. F. Van Loon and
K. Stahl, "Candidate distributions for climatological drought indices (SPI and SPEI)",
*International Journal of Climatology* 35 (2015) 4027-4040. The formula holds at zero
too, so ``H(0) = p0 + (1 - p0) F(0)`` includes any fitted mass below zero (ADR-0015,
decision 10); the centre-of-mass zero handling those authors propose is not applied.

Parameters follow Hosking's conventions: location ``xi``, scale ``alpha`` and
shape ``k`` for the generalized logistic (GLO) and generalized extreme-value
(GEV) distributions, and mean ``mu``, standard deviation ``sigma`` and skewness
``gamma`` for Pearson type III (PE3). They map to SciPy as follows:

* GEV: ``scipy.stats.genextreme(c=k, loc=xi, scale=alpha)``; SciPy's ``c`` has
  the sign of Hosking's ``k``.
* PE3: ``scipy.stats.pearson3(skew=gamma, loc=mu, scale=sigma)``.
* GLO, ``F(x) = 1 / (1 + y**(1/k))`` with ``y = 1 - k (x - xi) / alpha``, is not
  ``scipy.stats.genlogistic``, which is a different family. For ``k < 0`` it is
  ``scipy.stats.fisk(c=-1/k, loc=xi + alpha/k, scale=-alpha/k)``; for ``k > 0``
  it is the reflection of that, since ``X ~ GLO(xi, alpha, k)`` exactly when
  ``-X ~ GLO(-xi, alpha, -k)``; for ``k = 0`` it is
  ``scipy.stats.logistic(loc=xi, scale=alpha)``.
"""

import logging
from collections.abc import Callable
from functools import partial
from typing import Any, Literal, NamedTuple, TypeVar, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate, special, stats
from scipy.optimize import elementwise

from climate_indices import _native_backend

# this family's switch on the optional Rust kernels (climate_indices._native_backend);
# None keeps samlmu_censored, fit_censored, fit_zero_inflated and cdf_zero_inflated
# on their pure-Python implementations
_native = _native_backend.EXTENSION

__all__ = [
    "MIN_VALUES_FOR_LMOMENTS",
    "cdfgev",
    "cdfglo",
    "cdfpe3",
    "cdf_zero_inflated",
    "fit",
    "fit_censored",
    "fit_gev",
    "fit_gev_spatial",
    "fit_glo",
    "fit_glo_spatial",
    "fit_spatial",
    "fit_zero_inflated",
    "pelgev",
    "pelglo",
    "pelpe3",
    "samlmu",
    "samlmu_censored",
]

MIN_VALUES_FOR_LMOMENTS = 4

_logger = logging.getLogger(__name__)

_LN2 = np.log(2.0)
_LN3 = np.log(3.0)

# |k| below which (1 - Gamma(1 + k)) / k and the GLO location term use their series
_GAMMA_SERIES_LIMIT = 1e-2
_GLO_SERIES_LIMIT = 1e-3

# |tau_3| below which a Pearson III fit is the normal distribution; the skew dropped is below 1e-7
_PE3_NORMAL_LIMIT = 1e-8
# |k| at or below which fit_glo() and fit_glo_spatial() return the plain logistic, the
# cutoff the log-logistic transforms and the Rust fitter apply
_GLO_FIT_ZERO_SHAPE_LIMIT = 1e-6
# gamma shape from which the large-shape expansion replaces the incomplete-beta root: there the
# expansion is good to 1e-12 and scipy.special.betainc is not
_PE3_ASYMPTOTIC_SHAPE = 1000.0
# 1 - |tau_3| below which the gamma shape comes from its series in that gap: the incomplete-beta
# root cancels there, with a relative error of a few 1e-15 / gap
_PE3_SERIES_GAP = 1e-3
# shape / gap in ascending powers of the gap: the exact relation, analytic at shape zero,
# inverted as a Taylor series at 90 digits with mpmath. The first term is 1 / (4 ln 2), and
# below _PE3_SERIES_GAP the truncation and the rounded coefficients together are under 2e-17,
# relative, of which the truncation is 2.3e-18
_PE3_SERIES_COEFFICIENTS = (
    0.36067376022224085,
    0.4100394683313948,
    0.4736944846139083,
    0.5481586914993117,
    0.631558408343533,
    0.7226182149896277,
)

# abs(k) below which the censored-fit weights, 0/0 at k = 0, are read from the cubic through
# k = -2h, -h, h and 2h
_CENSORED_SERIES_LIMIT = 1e-3
# the same for Pearson III, whose gamma shape 4 / skew**2 is infinite at zero skew and whose quadrature
# stops converging for some columns below abs(skew) of about 3e-3 (a gamma shape of 4e5); the cubic
# agrees with direct evaluation to 1e-9 and with the normal limit to 2e-9 at this step
_PE3_CENSORED_SERIES_LIMIT = 1e-2
# tanhsinh with its default minimum level of 2 converges falsely at isolated skews, giving an E_1 or E_2
# wrong by up to 1e-2 with no warning (7 of 400,000 random skews without censoring were off by more than
# 1e-9, the worst by 9e-6); from level 5 on, none of 1,600,000 was, against the closed form
_PE3_QUADRATURE_MINLEVEL = 5
# scipy 1.15's tanhsinh error estimate, not yet clipped to the last difference, stalls a few large-skew
# columns past its default maximum level of 10 on some CPUs (a skew of 4.98 needs 12); columns that
# converge sooner are unchanged
_PE3_QUADRATURE_MAXLEVEL = 12
# the quadrature stops where the survival probability is this fraction of A_0; the tail beyond it is
# about this fraction of the integral
_PE3_QUADRATURE_TAIL = 1e-17
# columns per tanhsinh call, which holds about 100 kB per column; this bounds the memory of a large grid
_PE3_QUADRATURE_CHUNK = 1024
# abs(skew) of the bracket a Pearson III censored fit is solved in: a gamma shape of 0.04, past
# a complete-sample L-skewness of 0.9
_PE3_CENSORED_SKEW_LIMIT = 10.0
# the shape bracket of a censored fit stops short of -1, where the mean stops existing
_CENSORED_SHAPE_FLOOR = -1.0 + 1e-9
# censored share above which a censored fit is refused: the weights cancel as it nears 1. Against
# 60-digit arithmetic the shape is good to about 2e-5 here, and to only a few 1e-2 at 0.9999;
# the Pearson III skew is good to 4e-5 at 0.999 for a skew of -2, from moments exact to 50 digits
_CENSORED_SHARE_LIMIT = 0.999

_FloatResult = np.ndarray | np.float64
_Parameters = tuple[_FloatResult, _FloatResult, _FloatResult]
_Estimator = Callable[[ArrayLike, ArrayLike, ArrayLike], _Parameters]


def _raw_moments(
    values: ArrayLike, *, center: bool = False, threshold: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample size, l1, l2 and t3 along axis 0, without screening degenerate samples.

    With a ``threshold``, an observation at or below it keeps its rank and counts as zero.
    """
    data: NDArray[np.float64] = np.ma.filled(np.ma.asarray(values, dtype=float), np.nan)
    # time goes last and contiguous, and one rank at a time is accumulated across every cell:
    # This keeps each cell's summation order independent of the block shape. The legacy
    # fits use uncentered values to match the Rust kernel; samlmu centers the values.
    ordered = np.sort(np.ascontiguousarray(np.moveaxis(data, 0, -1)), axis=-1)  # NaNs sort last
    if threshold is not None:
        # after the sort, so that ranks stay those of the observations; NaN compares false and
        # an infinite observation is not censored but left for the non-finite screen
        ordered = np.where(np.isfinite(ordered) & (ordered <= threshold), 0.0, ordered)
    count = np.count_nonzero(~np.isnan(ordered), axis=-1, keepdims=True)
    rank = np.arange(ordered.shape[-1], dtype=float)
    in_sample = rank < count

    sums = np.zeros(ordered.shape[:-1] + (3,))
    offset: float | np.ndarray = 0.0
    constant: bool | np.ndarray = False
    if ordered.shape[-1]:
        # not the end values: censoring at a negative threshold leaves the zeros out of order
        lowest = np.fmin.reduce(ordered, axis=-1)
        highest = np.fmax.reduce(ordered, axis=-1)
        constant = lowest == highest
        if center:
            # Center towards zero to preserve small spreads without increasing any magnitude.
            offset = np.where(lowest > 0.0, lowest, np.where(highest < 0.0, highest, 0.0))
    with np.errstate(all="ignore"):
        for index in range(ordered.shape[-1]):
            value = ordered[..., index]
            if center:
                value = value - offset
            value = np.where(in_sample[..., index], value, 0.0)
            sums[..., 0] += value
            term = value * index
            sums[..., 1] += term
            sums[..., 2] += term * (index - 1.0)

        sample_size = count[..., 0]
        sums[..., 0] /= sample_size
        y = sample_size - 1.0
        z = sample_size * y
        sums[..., 1] /= z
        sums[..., 2] /= z * (y - 1.0)
        # Hosking's SAMLMR combination, in the operation order the Rust kernel uses
        l2 = 2.0 * sums[..., 1] - sums[..., 0]
        t3 = (sums[..., 0] - 6.0 * sums[..., 1] + 6.0 * sums[..., 2]) / l2
        # a constant sample has no spread; its sums can carry a rounding residue (#1583)
        l2 = np.where(constant, 0.0, l2)
        l1 = sums[..., 0] + offset if center else sums[..., 0]
    return count[..., 0], l1, l2, t3


def samlmu(values: ArrayLike) -> np.ndarray:
    """
    Sample L-moments of each column, from unbiased probability-weighted moments.

    :param values: observations along axis 0, shaped (time,) or (time, ``*cells``);
        NaN and masked observations are ignored column by column
    :return: array shaped (3, ``*cells``) holding l1, l2 and the L-skewness t3; all three
        are NaN for a column with fewer than four values, with non-finite moments, or with l2 <= 0
    """
    return _screened_moments(values)


def samlmu_censored(values: ArrayLike, threshold: float) -> np.ndarray:
    """
    Partial sample L-moments of each column, left-censored at ``threshold``.

    An observation at or below the threshold is censored: it counts towards the sample size
    and holds one of the lowest ranks, but contributes zero to the unbiased partial
    probability-weighted moments, which estimate the integral of ``x(F) F**r`` from
    ``F(threshold)`` to 1. The three results combine those moments as L-moments are
    combined. With nothing censored they equal :func:`samlmu`; otherwise they are not the
    L-moments of the distribution, and :func:`pelglo`, :func:`pelgev` and :func:`pelpe3`
    must not be given them; :func:`fit_censored` fits the GEV, GLO and Pearson III to a censored sample.

    With a negative threshold the surviving negative values rank above the zeros that stand
    for censored ones, so the partial l2 can be negative; t3 is unstable where it is near zero.

    :param values: observations along axis 0, shaped (time,) or (time, ``*cells``);
        NaN and masked observations are ignored column by column, and an unmasked infinite
        observation makes its column NaN
    :param threshold: one finite real censoring bound shared by all columns, rounded to
        the precision of floating-point ``values``
    :return: array shaped (3, ``*cells``) holding the partial l1, l2 and t3; all three are
        NaN for a column with fewer than four values, censored ones included, with
        non-finite moments, or with a partial l2 of zero, as when every value is censored
    :raises ValueError: the threshold is not a number, or is not finite even after rounding
        to the precision of floating-point ``values``
    """
    data: np.ndarray = np.ma.asarray(values)
    bound = _censoring_threshold(data=data, threshold=threshold)
    kernel = _native_kernel(values=values, name="samlmu_censored")
    if kernel is None:
        return _screened_moments(values=data, threshold=bound)
    block = cast(np.ndarray, values)
    return kernel(values=_native_backend.as_columns(block), threshold=bound).reshape(3, *block.shape[1:])


def _censoring_threshold(data: np.ndarray, threshold: float) -> float:
    """The censoring bound as a finite float, in the precision of floating-point ``data``."""
    if isinstance(threshold, (np.ndarray, np.complexfloating)) and (
        threshold.ndim != 0 or np.iscomplexobj(threshold) or np.ma.is_masked(threshold)
    ):
        raise ValueError(f"The censoring threshold must be a real scalar, not {threshold!r}")
    try:
        threshold = float(threshold)
    except (TypeError, ValueError) as error:
        raise ValueError(f"The censoring threshold must be a number, not {threshold!r}") from error
    except OverflowError as error:
        raise ValueError("The censoring threshold must be finite") from error
    if np.issubdtype(data.dtype, np.floating):
        # compare in the data's own precision, as ``values <= threshold`` does
        with np.errstate(over="ignore"):
            threshold = float(data.dtype.type(threshold))
    # checked after the narrowing too: a coarse dtype turns a large threshold into an infinity
    if not np.isfinite(threshold):
        raise ValueError("The censoring threshold must be finite")
    return threshold


def _screened_moments(values: ArrayLike, threshold: float | None = None) -> np.ndarray:
    """Centered sample moments shaped (3, ``*cells``), NaN where a column cannot supply them."""
    count, l1, l2, t3 = _raw_moments(values, center=True, threshold=threshold)
    # an infinite observation, or a moment that overflowed, is not a usable sample
    finite = np.isfinite(l1) & np.isfinite(l2) & np.isfinite(t3)
    # zeros ranked below negative survivors can give a censored series a negative partial l2
    has_scale = l2 > 0.0 if threshold is None else l2 != 0.0  # NOSONAR (S1244) only an exactly zero scale is degenerate
    degenerate = (count < MIN_VALUES_FOR_LMOMENTS) | ~has_scale | ~finite
    return np.where(degenerate, np.nan, np.stack([l1, l2, t3]))


def _screen(l1: ArrayLike, l2: ArrayLike, t3: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Broadcast the L-moments, replacing every unusable set (l2 <= 0 or abs(t3) >= 1) with NaN."""
    l1, l2, t3 = np.broadcast_arrays(np.asarray(l1, float), np.asarray(l2, float), np.asarray(t3, float))
    valid = np.isfinite(l1) & np.isfinite(l2) & (l2 > 0.0) & (np.abs(t3) < 1.0)
    return np.where(valid, l1, np.nan), np.where(valid, l2, np.nan), np.where(valid, t3, np.nan)


def pelglo(l1: ArrayLike, l2: ArrayLike, t3: ArrayLike) -> _Parameters:
    """
    Generalized logistic parameters from L-moments.

    :param l1: mean
    :param l2: L-scale
    :param t3: L-skewness
    :return: location xi, scale alpha and shape k; NaN where l2 <= 0 or abs(t3) >= 1
    """
    l1, l2, t3 = _screen(l1, l2, t3)
    k = -t3
    with np.errstate(all="ignore"):
        magnitude = np.abs(k)
        # Reflect sin(pi*abs(k)) about pi/2 to retain the distance to unit shape.
        gap = 1.0 - magnitude
        ratio = np.sinc(np.minimum(magnitude, gap)) * np.where(magnitude > 0.5, gap / magnitude, 1.0)
        alpha = l2 * ratio
        # (l2 - alpha) / k cancels for small k; the series for the correction does not.
        angle = np.pi * k
        series = np.pi * (angle / 6.0 + 7.0 * angle**3 / 360.0 + 31.0 * angle**5 / 15120.0)
        xi = l1 + np.where(magnitude < _GLO_SERIES_LIMIT, alpha * series, (l2 - alpha) / k)
    return xi[()], alpha[()], k[()]


def _gev_shape(t3: np.ndarray) -> np.ndarray:
    """Solve (1 - 3**-k) / (1 - 2**-k) = (3 + t3) / 2 for k > -1 by Newton-Raphson; NaN passes through."""
    c = 2.0 / (3.0 + t3) - _LN2 / _LN3
    k = 7.8590 * c + 2.9554 * c**2
    delta = _LN3 - _LN2
    # The ratio decreases from 2 to 1. Work with the gap to each limit to retain tail precision.
    active = np.ones(np.shape(t3), dtype=bool)
    for _ in range(100):
        # exprel(x) = expm1(x) / x carries the k -> 0 limit
        ratio = _LN3 * special.exprel(-k * _LN3) / (_LN2 * special.exprel(-k * _LN2))
        near_zero = np.abs(k) < 1e-6
        away = np.where(near_zero, 1.0, k)
        log_slope = np.where(
            near_zero,
            (_LN2 - _LN3) / 2.0,
            _LN3 / np.expm1(away * _LN3) - _LN2 / np.expm1(away * _LN2),
        )
        lower_gap = np.exp(-k * _LN2) * delta * special.exprel(-k * delta) / (_LN2 * special.exprel(-k * _LN2))
        near_upper = k < -0.5
        upper_k = np.where(near_upper, k, -0.5)
        d = upper_k + 1.0
        upper_gap = (4.0 * np.expm1(-d * _LN2) - 3.0 * np.expm1(-d * _LN3)) / np.expm1(-upper_k * _LN2)
        residual = np.where(near_upper, (1.0 - t3) / 2.0 - upper_gap, lower_gap - (1.0 + t3) / 2.0)
        updated = k - residual / (ratio * log_slope)
        updated = np.where(updated <= -1.0, np.maximum((k - 1.0) / 2.0, np.nextafter(-1.0, 0.0)), updated)
        # a cell at float noise of the root oscillates between two neighbors; freeze it there
        moved = np.abs(updated - k) > 1e-15 * np.maximum(1.0, np.abs(k))
        # a converged cell is frozen, so its result does not depend on the rest of the block
        k = np.where(active, updated, k)
        active = active & moved
        if not np.any(active):
            break
    return cast(np.ndarray, k)


def _gamma_term(k: np.ndarray) -> np.ndarray:
    """(1 - Gamma(1 + k)) / k, equal to the Euler constant at k = 0."""
    near_zero = np.abs(k) < _GAMMA_SERIES_LIMIT
    small = np.where(near_zero, k, 0.0)
    # ln Gamma(1 + k) / k = -euler + sum over n >= 2 of -zeta(n) (-k)**(n - 1) / n
    log_over_k = -np.euler_gamma - sum(special.zeta(n) * (-small) ** (n - 1) / n for n in range(2, 10))
    series = -log_over_k * special.exprel(small * log_over_k)
    away = np.where(near_zero, 1.0, k)
    return cast(np.ndarray, np.where(near_zero, series, (1.0 - special.gamma(1.0 + away)) / away))


def pelgev(l1: ArrayLike, l2: ArrayLike, t3: ArrayLike) -> _Parameters:
    """
    Generalized extreme-value parameters from L-moments.

    :param l1: mean
    :param l2: L-scale
    :param t3: L-skewness
    :return: location xi, scale alpha and shape k; NaN where l2 <= 0 or abs(t3) >= 1
    """
    l1, l2, t3 = _screen(l1, l2, t3)
    with np.errstate(all="ignore"):
        k = _gev_shape(t3)
        # k / (1 - 2**-k) = 1 / (ln 2 exprel(-k ln 2))
        alpha = l2 / (_LN2 * special.exprel(-k * _LN2) * special.gamma(1.0 + k))
        xi = l1 - alpha * _gamma_term(k)
    return xi[()], alpha[()], k[()]


def _pe3_start_shape(abs_t3: np.ndarray) -> np.ndarray:
    """Rational approximation of the gamma shape with L-skewness ``abs_t3``; good to about 3e-5."""
    with np.errstate(all="ignore"):
        z = 3.0 * np.pi * abs_t3**2
        low = (1.0 + 0.2906 * z) / (z + 0.1882 * z**2 + 0.0442 * z**3)
        z_high = 1.0 - abs_t3
        high = (0.36067 * z_high - 0.59567 * z_high**2 + 0.25361 * z_high**3) / (
            1.0 - 2.78861 * z_high + 2.56096 * z_high**2 - 0.77045 * z_high**3
        )
        # the cutoff crates/climate-indices/src/pearson.rs also applies to its start
        return np.asarray(np.where(abs_t3 < 0.333333333, low, high))


def _pe3_gamma_shape(abs_t3: np.ndarray) -> np.ndarray:
    """Gamma shape whose L-skewness is ``abs_t3``, for 0 < abs_t3 < 1; NaN passes through."""
    shape = _pe3_start_shape(abs_t3)
    with np.errstate(all="ignore"):
        # inverse of tau_3 = (1 + 11/216/a - 0.026138/a**2 ...) / sqrt(3 pi a); the last
        # coefficient was obtained numerically by high-precision quadrature
        leading = 1.0 / (3.0 * np.pi * abs_t3**2)
        expansion = leading + 11.0 / 108.0 - 0.0600566 / leading
        large = leading >= _PE3_ASYMPTOTIC_SHAPE
        # Near unit L-skewness, betainc loses the gap to 2/3. Sum the series in that gap instead.
        gap = 1.0 - abs_t3
        small = gap < _PE3_SERIES_GAP
        series = gap * np.polynomial.polynomial.polyval(gap, _PE3_SERIES_COEFFICIENTS)
    shape = np.where(small, series, np.where(large, expansion, shape))
    solve = ~(large | small) & np.isfinite(shape)
    if solve.any():
        start = shape[solve]
        root = elementwise.find_root(
            lambda a, target: 6.0 * special.betainc(a, 2.0 * a, 1.0 / 3.0) - 3.0 - target,
            (0.9 * start, 1.1 * start),
            args=(np.asarray(abs_t3)[solve],),
        )
        # a failed solve keeps the rational start, as the Rust kernel's unwrap_or does
        shape[solve] = np.where(root.success, root.x, start)
    return shape


def pelpe3(l1: ArrayLike, l2: ArrayLike, t3: ArrayLike) -> _Parameters:
    """
    Pearson type III parameters from L-moments.

    :param l1: mean
    :param l2: L-scale
    :param t3: L-skewness
    :return: mean mu, standard deviation sigma and skewness gamma; NaN where l2 <= 0
        or abs(t3) >= 1. The fit uses the normal limit when abs(t3) <= 1e-8.
    """
    l1, l2, t3 = _screen(l1, l2, t3)
    normal = np.abs(t3) <= _PE3_NORMAL_LIMIT
    shape = _pe3_gamma_shape(np.where(normal, np.nan, np.abs(t3)))
    with np.errstate(all="ignore"):
        # poch(a, 1/2) = Gamma(a + 1/2) / Gamma(a), accurate where a difference of gammaln cancels
        scale_factor = np.sqrt(np.pi) * (np.sqrt(shape) / special.poch(shape, 0.5))
        sigma = l2 * np.where(normal, np.sqrt(np.pi), scale_factor)
        gamma = np.where(normal, 0.0, np.sign(t3) * 2.0 / np.sqrt(shape))
    return l1[()], sigma[()], gamma[()]


def _reduced_variate(x: ArrayLike, xi: ArrayLike, alpha: ArrayLike, k: ArrayLike) -> np.ndarray:
    """-log(1 - k (x - xi) / alpha) / k, infinite outside the support; (x - xi) / alpha at k = 0."""
    x, xi, alpha, k = (np.asarray(item, float) for item in (x, xi, alpha, k))
    with np.errstate(all="ignore"):
        scale = np.where(alpha > 0.0, alpha, np.nan)
        delta = x - xi
        z = delta / scale
        overflow = np.isinf(delta) & np.isfinite(x) & np.isfinite(xi)
        if np.any(overflow):
            z = np.where(overflow, x / scale - xi / scale, z)
        argument = -k * z
        # Use the limit when the logarithm would lose the shape factor to rounding.
        use_limit = (k == 0.0) | (np.abs(argument) < np.finfo(float).eps / 2.0)  # NOSONAR (S1244)
        return cast(np.ndarray, np.where(use_limit, z, -np.log1p(np.maximum(argument, -1.0)) / k))


def cdfglo(x: ArrayLike, xi: ArrayLike, alpha: ArrayLike, k: ArrayLike) -> _FloatResult:
    """
    Generalized logistic cumulative distribution function.

    :param x: quantiles
    :param xi: location
    :param alpha: scale, positive
    :param k: shape
    :return: non-exceedance probabilities, 0 or 1 beyond the bound of the support
    """
    return cast("_FloatResult", special.expit(_reduced_variate(x, xi, alpha, k))[()])


def cdfgev(x: ArrayLike, xi: ArrayLike, alpha: ArrayLike, k: ArrayLike) -> _FloatResult:
    """
    Generalized extreme-value cumulative distribution function.

    :param x: quantiles
    :param xi: location
    :param alpha: scale, positive
    :param k: shape
    :return: non-exceedance probabilities, 0 or 1 beyond the bound of the support
    """
    with np.errstate(over="ignore"):
        return cast("_FloatResult", np.exp(-np.exp(-_reduced_variate(x, xi, alpha, k)))[()])


def cdfpe3(x: ArrayLike, mu: ArrayLike, sigma: ArrayLike, gamma: ArrayLike) -> _FloatResult:
    """
    Pearson type III cumulative distribution function, evaluated by ``scipy.stats.pearson3``.

    :param x: quantiles
    :param mu: mean
    :param sigma: standard deviation, positive
    :param gamma: skewness; SciPy treats abs(gamma) below about 1.6e-5 as normal
    :return: non-exceedance probabilities
    """
    scale = np.asarray(sigma, float)
    return np.asarray(stats.pearson3.cdf(x, gamma, loc=mu, scale=np.where(scale > 0.0, scale, np.nan)))[()]


_Entry = TypeVar("_Entry")


def _by_distribution(table: dict[str, _Entry], distribution: str) -> _Entry:
    """The entry for a distribution name."""
    if not isinstance(distribution, str) or distribution not in table:
        raise ValueError(f"Unknown distribution {distribution!r}; expected one of {', '.join(table)}")
    return table[distribution]


def _gev_upper_integral(order: int, shape: np.ndarray, censored_share: np.ndarray) -> np.ndarray:
    """Integral of (-log F)**k * F**r over censored_share < F < 1, for the GEV quantile; k > -1."""
    with np.errstate(divide="ignore"):
        limit = -(order + 1.0) * np.log(censored_share)
    complete = np.exp(special.gammaln(1.0 + shape) - (1.0 + shape) * np.log(order + 1.0))
    return cast(np.ndarray, complete * special.gammainc(1.0 + shape, limit))


def _glo_upper_integral(order: int, shape: np.ndarray, censored_share: np.ndarray) -> np.ndarray:
    """Integral of ((1 - F) / F)**k * F**r over censored_share < F < 1, for the GLO quantile; abs(k) < 1."""
    first, second = order + 1.0 - shape, 1.0 + shape
    return cast(np.ndarray, special.beta(first, second) * special.betaincc(first, second, censored_share))


_UpperIntegral = Callable[[int, np.ndarray, np.ndarray], np.ndarray]


def _indicator_moments(censored_share: np.ndarray) -> list[np.ndarray]:
    """A_r, the integral of F**r over censored_share < F < 1, for r = 0, 1, 2."""
    with np.errstate(divide="ignore"):
        log_share = np.log(censored_share)
    return [-np.expm1(order * log_share) / order for order in (1.0, 2.0, 3.0)]


def _direct_weights(shape: np.ndarray, censored_share: np.ndarray, integral: _UpperIntegral) -> np.ndarray:
    """The weights of :func:`_censored_weights` from their closed forms, undefined at k = 0."""
    a0, a1, a2 = _indicator_moments(censored_share=censored_share)
    c0, c1, c2 = (integral(order, shape, censored_share) for order in (0, 1, 2))
    return np.stack([c0 * a1 - c1 * a0, c0 * a2 - c2 * a0, a0 - c0]) / shape


def _gamma_survival(order: np.ndarray, variate: np.ndarray, positive: np.ndarray) -> np.ndarray:
    """S = 1 - F where the standardized Pearson III variable has the gamma ``variate``, tail of shape ``order``."""
    return np.where(positive, special.gammaincc(order, variate), special.gammainc(order, variate))


def _pe3_integrand(
    variate: np.ndarray, power: np.ndarray, order: np.ndarray, positive: np.ndarray, a0: np.ndarray, f0: np.ndarray
) -> np.ndarray:
    """S (F - F_0) (1 + F + F_0)**power, with F = 1 - S, at a gamma ``variate``."""
    s = _gamma_survival(order=order, variate=variate, positive=positive)
    return s * (a0 - s) * (2.0 + f0 - s) ** power


def _pe3_direct_weights(shape: np.ndarray, censored_share: np.ndarray) -> np.ndarray:
    """
    The Pearson III weights of :func:`_censored_weights` by quadrature, undefined at zero skew.

    The chunk size bounds the quadrature workspace. The output grows with the grid.
    """
    k, share = np.broadcast_arrays(np.asarray(shape, float), np.asarray(censored_share, float))
    flat_shape, flat_share = k.ravel(), share.ravel()
    weights = np.empty((3, flat_shape.size))
    for start in range(0, flat_shape.size, _PE3_QUADRATURE_CHUNK):
        chunk = slice(start, start + _PE3_QUADRATURE_CHUNK)
        weights[:, chunk] = _pe3_chunk_weights(shape=flat_shape[chunk], censored_share=flat_share[chunk])
    return weights.reshape((3, *k.shape))


def _pe3_chunk_weights(shape: np.ndarray, censored_share: np.ndarray) -> np.ndarray:
    """
    The Pearson III weights of :func:`_pe3_direct_weights` for one chunk of columns.

    The standardized variable (mean 0, standard deviation 1, skewness ``shape``) is a gamma variate
    of shape a = 4 / skew**2, scaled by 1 / sqrt(a) and reflected for a negative skew. Its partial
    PWMs are beta_r = mu A_r + sigma H_r with H_r the integral of x(F) F**r above F_0, and
    beta_r A_0 - beta_0 A_r = sigma E_r with E_r = A_0 H_r - A_r H_0. As A_0 F**r - A_r integrates to
    zero over (F_0, 1), integration by parts gives these integrals over the standardized variable
    z above the threshold, with S = 1 - F:

        E_1 = A_0 / 2 integral of S (F - F_0) dz,   E_2 = A_0 / 3 integral of S (F - F_0) (1 + F + F_0) dz

    The change to the gamma variate y reverses the limits for negative skew.
    Both integrands are nonnegative. This avoids subtracting nearly equal moments to obtain E_r.
    H_0 = sqrt(a) abs(S_{a+1}(t_0) - S_a(t_0)), with S_a the incomplete gamma tail and t_0 the gamma
    variate at the threshold.

    ``scipy.integrate.tanhsinh`` integrates over the gamma variate, from the threshold to the quantile
    where S is ``_PE3_QUADRATURE_TAIL`` of A_0, from at least ``_PE3_QUADRATURE_MINLEVEL`` levels on,
    to at most ``_PE3_QUADRATURE_MAXLEVEL``. A column whose integrals do not converge is NaN.
    """
    k, share = np.broadcast_arrays(np.asarray(shape, float), np.asarray(censored_share, float))
    gamma_shape = 4.0 / k**2
    positive = k > 0.0
    root = np.sqrt(gamma_shape)
    a0 = _indicator_moments(censored_share=share)[0]

    # The variate increases with z for a positive skew and decreases with it for a negative one, so
    # the threshold is the lower limit of the integral in the first case and the upper in the second.
    # It is read from the censored share itself, not from 1 - share.
    tail = np.maximum(a0 * _PE3_QUADRATURE_TAIL, np.finfo(float).tiny)
    probability = np.maximum(share, np.finfo(float).tiny)
    lower = special.gammaincinv(gamma_shape, np.where(positive, probability, tail))
    upper = special.gammainccinv(gamma_shape, np.where(positive, tail, probability))
    threshold = np.where(positive, lower, upper)

    power = np.array([0.0, 1.0]).reshape((2,) + (1,) * k.ndim)
    result = integrate.tanhsinh(
        _pe3_integrand,
        lower,
        upper,
        args=(power, gamma_shape, positive, a0, share),
        minlevel=_PE3_QUADRATURE_MINLEVEL,
        maxlevel=_PE3_QUADRATURE_MAXLEVEL,
    )
    h0 = root * np.abs(
        _gamma_survival(order=gamma_shape + 1.0, variate=threshold, positive=positive)
        - _gamma_survival(order=gamma_shape, variate=threshold, positive=positive)
    )
    weights = np.stack([a0 * result.integral[0] / (2.0 * root), a0 * result.integral[1] / (3.0 * root), h0])
    return np.where(result.success.all(axis=0), weights, np.nan)


class _CensoredFamily(NamedTuple):
    """What a censored fit needs of a distribution: its weights, their series step and shape bracket."""

    weights: Callable[..., np.ndarray]
    series_limit: float
    bracket: tuple[float, float]


# the weights of each distribution, the step of their near-zero cubic and the shape bracket it is
# solved in; for Pearson III the shape is the skewness
_CENSORED: dict[str, _CensoredFamily] = {
    "gev": _CensoredFamily(
        partial(_direct_weights, integral=_gev_upper_integral), _CENSORED_SERIES_LIMIT, (_CENSORED_SHAPE_FLOOR, 10.0)
    ),
    "glo": _CensoredFamily(
        partial(_direct_weights, integral=_glo_upper_integral),
        _CENSORED_SERIES_LIMIT,
        (_CENSORED_SHAPE_FLOOR, -_CENSORED_SHAPE_FLOOR),
    ),
    "pe3": _CensoredFamily(
        _pe3_direct_weights, _PE3_CENSORED_SERIES_LIMIT, (-_PE3_CENSORED_SKEW_LIMIT, _PE3_CENSORED_SKEW_LIMIT)
    ),
}


def _censored_weights(shape: ArrayLike, censored_share: ArrayLike, distribution: str) -> np.ndarray:
    """
    Shape-dependent weights of the population partial PWMs, stacked as (E1, E2, H0).

    With the quantile x(F) = xi + alpha h(F), h = (1 - exp(k L(F))) / k, the GEV and GLO partial
    PWMs are beta_r = xi A_r + alpha H_r, where H_r = (A_r - C_r) / k and C_r is the integral of
    :func:`_direct_weights`. Removing xi leaves beta_r A_0 - beta_0 A_r = alpha E_r with
    E_r = (C_0 A_r - C_r A_0) / k, written so that the A_0 A_r terms, which swamp C_r at a large
    shape, cancel on paper. Pearson III has the same form with xi, alpha and h its mean, standard
    deviation and standardized quantile; see :func:`_pe3_direct_weights`.

    The direct formulas are undefined at zero shape. Within a family's series limit h, use the
    cubic through the direct weights at -2h, -h, h and 2h.
    """
    direct, step, _ = _by_distribution(table=_CENSORED, distribution=distribution)
    k, share = np.broadcast_arrays(np.asarray(shape, float), np.asarray(censored_share, float))
    small = np.abs(k) < step
    weights = direct(shape=np.where(small, step, k), censored_share=share)
    if small.any():
        near_share = share[small]
        far_low, low, high, far_high = (
            direct(shape=np.full(near_share.shape, node * step), censored_share=near_share)
            for node in (-2.0, -1.0, 1.0, 2.0)
        )
        inner_even, outer_even = (low + high) / 2.0, (far_low + far_high) / 2.0
        inner_odd, outer_odd = (high - low) / 2.0, (far_high - far_low) / 2.0
        quadratic = (outer_even - inner_even) / 3.0
        cubic = (outer_odd - 2.0 * inner_odd) / 6.0
        t = k[small] / step
        weights[:, small] = inner_even - quadratic + t * (inner_odd - cubic + t * (quadratic + t * cubic))
    return weights


def _fit_partial(
    moments: np.ndarray, censored_share: ArrayLike, distribution: str, *, origin: float | np.ndarray = 0.0
) -> tuple[_FloatResult, _FloatResult, _FloatResult]:
    """
    Parameters whose population partial L-moments above ``censored_share`` are ``moments``.

    :param moments: l1, l2 and t3, the partial PWMs combined as :func:`samlmu_censored` returns
        them, stacked along axis 0
    :param censored_share: F(x0), the probability below the censoring point, in [0, 1)
    :param distribution: ``"gev"``, ``"glo"`` or ``"pe3"``
    :param origin: offset to restore to the fitted location
    :return: location, scale and shape (mean, standard deviation and skewness for ``"pe3"``).
        The fit returns NaN for a censored share above 0.999, a shape outside its bracket, a
        non-finite parameter, or a non-positive scale.
    """
    bracket = _by_distribution(table=_CENSORED, distribution=distribution).bracket
    l1, l2, t3, share = np.broadcast_arrays(*np.asarray(moments, float), np.asarray(censored_share, float))
    a0 = _indicator_moments(censored_share=share)[0]
    with np.errstate(all="ignore"):
        # beta_1 A_0 - beta_0 A_1 and beta_2 A_0 - beta_0 A_2, written in the L-moments: a sum with
        # a large l1 would round the spread away, and the l1 terms vanish when nothing is censored
        difference = a0 * (l2 - share * l1) / 2.0
        target = a0 * ((t3 + 3.0) * l2 - 2.0 * share * (1.0 + share) * l1) / 6.0 / difference

    def residual(k: np.ndarray, target: np.ndarray, share: np.ndarray) -> np.ndarray:
        e1, e2, _ = _censored_weights(shape=k, censored_share=share, distribution=distribution)
        return cast(np.ndarray, e2 / e1 - target)

    shape = np.full(target.shape, np.nan)
    scale = np.full_like(shape, np.nan)
    loc = np.full_like(shape, np.nan)
    complete_pe3 = (distribution == "pe3") & (share == 0.0)  # NOSONAR (S1244) no observations were censored
    solve = ~complete_pe3 & (share <= _CENSORED_SHARE_LIMIT) & (difference > 0.0) & np.isfinite(target)
    with np.errstate(all="ignore"):
        if solve.any():
            root = elementwise.find_root(residual, bracket, args=(target[solve], share[solve]))
            shape[solve] = np.where(root.success, root.x, np.nan)
            fitted = np.isfinite(shape)
            e1, _, h0 = _censored_weights(shape=shape[fitted], censored_share=share[fitted], distribution=distribution)
            scale[fitted] = difference[fitted] / e1
            loc[fitted] = (l1[fitted] - scale[fitted] * h0) / a0[fitted]
        if complete_pe3.any():
            mean, sd, skew = pelpe3(l1[complete_pe3], l2[complete_pe3], t3[complete_pe3])
            loc[complete_pe3], scale[complete_pe3] = mean, sd
            shape[complete_pe3] = np.where((skew > bracket[0]) & (skew < bracket[1]), skew, np.nan)
        loc = origin + loc
    valid = np.isfinite(shape) & np.isfinite(loc) & np.isfinite(scale) & (scale > 0.0)
    loc, scale, shape = (np.where(valid, item, np.nan)[()] for item in (loc, scale, shape))
    return loc, scale, shape


def _native_kernel(values: ArrayLike, name: str) -> Callable[..., Any] | None:
    """
    The Rust kernel ``name`` when it can take ``values`` as they are, else None.

    ``values`` must be a plain float64 ndarray with a time axis, the floating-point reporting
    policy must be one the kernels keep, and the extension must be loaded with the kernel.
    """
    if not isinstance(values, np.ndarray) or values.ndim < 1 or not _native_backend.takes(values):
        return None
    native = _native_backend.kernels(_native, name)
    return None if native is None else getattr(native, name)


def _native_fit_censored(
    values: np.ndarray, threshold: float, distribution: Literal["gev", "glo"]
) -> tuple[_FloatResult, _FloatResult, _FloatResult] | None:
    """Run ``fit_censored`` through the Rust kernel when inputs and policy allow, else return None."""
    kernel = _native_kernel(values=values, name="fit_censored")
    if kernel is None:
        return None
    cell_shape = values.shape[1:]
    block = _native_backend.as_columns(values)
    locs, scales, shapes = kernel(block, threshold, distribution)
    return (
        locs.reshape(cell_shape)[()],
        scales.reshape(cell_shape)[()],
        shapes.reshape(cell_shape)[()],
    )


def fit_censored(
    values: ArrayLike, threshold: float, distribution: Literal["gev", "glo", "pe3"]
) -> tuple[_FloatResult, _FloatResult, _FloatResult]:
    """
    Fit a GEV, GLO or Pearson III distribution to each column, left-censored at ``threshold``.

    The estimate matches the partial probability-weighted moments of the excess above the
    threshold, with censored observations at zero, to their population values. It uses the
    observed censored share as an estimate of F(threshold), not as a constraint on the fitted
    CDF. Moving the data and the threshold together moves only the location, up to rounding.
    When no observations are censored, the fit uses the original values and agrees with
    :func:`pelgev`, :func:`pelglo` or :func:`pelpe3` of :func:`samlmu` within the shape bracket below.

    The shape is solved in (-1, 10) for the GEV, (-1, 1) for the GLO and, for Pearson III, the
    skewness in (-10, 10), a gamma shape of at least 0.04. The root loses precision as the censored
    share nears 1, so a column with more than 0.999 of its observations censored is not fitted.
    For Pearson III, columns without censored observations use :func:`pelpe3` directly. Columns
    with censored observations require numerical integration, which takes about 2 to 4 ms per column,
    two orders of magnitude more than a GEV or GLO fit. For strongly negative skew with a large
    censored share, the observations above the threshold are close to the upper bound. Their partial
    L-moments can lose precision, and the fit can be inaccurate or NaN.

    :param values: observations along axis 0, shaped (time,) or (time, ``*cells``);
        NaN and masked observations are ignored column by column, and an unmasked infinite
        observation makes its column NaN
    :param threshold: one finite real censoring bound shared by all columns, rounded to the
        precision of floating-point ``values``. The fit censors observations at or below it.
    :param distribution: ``"gev"``, ``"glo"`` or ``"pe3"``
    :return: location xi, scale alpha and shape k (mean mu, standard deviation sigma and skewness
        gamma for ``"pe3"``), each shaped ``cells``. All three are NaN for a column with fewer
        than four values above the threshold, with no spread above it, with a censored share
        above 0.999, or without a finite fit with positive scale in the bracket.
    :raises ValueError: the threshold is not a finite number, or the distribution is unknown
    """
    _by_distribution(table=_CENSORED, distribution=distribution)
    if distribution != "pe3" and type(values) is np.ndarray:
        threshold = _censoring_threshold(data=values, threshold=threshold)
        native_fit = _native_fit_censored(values=values, threshold=threshold, distribution=distribution)
        if native_fit is not None:
            return native_fit
        data: np.ndarray = np.ma.asarray(values)
    else:
        data = np.ma.asarray(values)
        threshold = _censoring_threshold(data=data, threshold=threshold)
    observations: np.ndarray = np.ma.filled(np.ma.asarray(data, dtype=float), np.nan)
    censored = np.isfinite(observations) & (observations <= threshold)
    censored_count = np.count_nonzero(censored, axis=0)
    observed = np.count_nonzero(~np.isnan(observations), axis=0)
    # An unused threshold can round away the spread or overflow the subtraction.
    origin = np.where(censored_count > 0, threshold, 0.0)
    with np.errstate(over="ignore"):
        moment_values = np.where(censored, 0.0, observations - origin)

    moments = _screened_moments(values=moment_values)
    above = np.where(censored, np.nan, moment_values)
    # without a spread above the threshold, only the error in the censored share gives a scale
    spread = np.fmin.reduce(above, axis=0, initial=np.inf) < np.fmax.reduce(above, axis=0, initial=-np.inf)
    usable = (observed - censored_count >= MIN_VALUES_FOR_LMOMENTS) & spread
    return _fit_partial(
        moments=np.where(usable, moments, np.nan),
        censored_share=censored_count / np.maximum(observed, 1),
        distribution=distribution,
        origin=origin,
    )


_ZERO_INFLATED: dict[str, tuple[_Estimator, Callable[..., _FloatResult]]] = {
    "pe3": (pelpe3, cdfpe3),
    "gev": (pelgev, cdfgev),
    "glo": (pelglo, cdfglo),
}


def fit_zero_inflated(
    values: ArrayLike, distribution: Literal["pe3", "gev", "glo"]
) -> tuple[_FloatResult, _FloatResult, _FloatResult, _FloatResult]:
    """
    Fit a zero-inflated distribution to each column of a non-negative series.

    The probability of zero is the share of zeros among the observations. The continuous
    part is fitted to the positive values alone, with :func:`samlmu` and :func:`pelpe3`,
    :func:`pelgev` or :func:`pelglo`.

    :param values: observations along axis 0, shaped (time,) or (time, ``*cells``);
        NaN and masked observations are ignored column by column
    :param distribution: ``"pe3"``, ``"gev"`` or ``"glo"``
    :return: probability of zero, location, scale and shape (mean, standard deviation and
        skewness for ``"pe3"``), each shaped ``cells``. The probability is NaN for a column
        without observations; the other three are NaN where fewer than four positive values
        remain, :func:`samlmu` rejects them, or the estimator rejects their L-moments
        (``abs(t3) >= 1``)
    :raises ValueError: an observation is negative, or the distribution is unknown
    """
    estimator, _ = _by_distribution(table=_ZERO_INFLATED, distribution=distribution)
    kernel = _native_kernel(values=values, name="zero_inflated_parameters")
    if kernel is not None:
        block = cast(np.ndarray, values)
        p0, loc, scale, shape = (
            part.reshape(block.shape[1:])[()]
            for part in kernel(values=_native_backend.as_columns(block), distribution=distribution)
        )
        return p0, loc, scale, shape
    data: np.ndarray = np.ma.filled(np.ma.asarray(values, dtype=float), np.nan)
    if np.any(data < 0.0):
        raise ValueError("A zero-inflated series cannot hold negative values")
    observed = np.count_nonzero(~np.isnan(data), axis=0)
    zeros = np.count_nonzero(data == 0.0, axis=0)  # NOSONAR (S1244) p0 counts exact zeros
    probability_of_zero = np.where(observed > 0, zeros / np.maximum(observed, 1), np.nan)
    loc, scale, shape = estimator(*samlmu(np.where(data == 0.0, np.nan, data)))  # NOSONAR (S1244) drop exact zeros
    return probability_of_zero[()], loc, scale, shape


def cdf_zero_inflated(
    x: ArrayLike,
    probability_of_zero: ArrayLike,
    loc: ArrayLike,
    scale: ArrayLike,
    shape: ArrayLike,
    distribution: Literal["pe3", "gev", "glo"],
) -> _FloatResult:
    """
    Cumulative distribution function of a zero-inflated distribution.

    The result is 0 below zero and ``p0 + (1 - p0) F(x)`` from zero up. ``F`` is not
    truncated at zero: where the fitted support reaches below zero, the mass below it joins
    the point mass, so ``H(0) = p0 + (1 - p0) F(0)`` exceeds ``p0``.

    :param x: quantiles; a masked quantile or parameter is missing
    :param probability_of_zero: ``p0``, between 0 and 1
    :param loc: location of ``F``, as :func:`fit_zero_inflated` returns it
    :param scale: scale of ``F``
    :param shape: shape of ``F``
    :param distribution: ``"pe3"``, ``"gev"`` or ``"glo"``
    :return: non-exceedance probabilities; NaN for a NaN quantile, for ``p0`` missing or
        outside [0, 1], and above zero for unusable parameters unless ``p0`` is 1. Unusable
        parameters (including nonfinite parameters and nonpositive scale) leave ``p0`` at zero
    :raises ValueError: the distribution is unknown
    """
    _, cdf = _by_distribution(table=_ZERO_INFLATED, distribution=distribution)
    kernel = _native_kernel(values=x, name="zero_inflated_cdf")
    if kernel is not None:
        block = cast(np.ndarray, x)
        # one parameter per column; a Python float, a masked array, or a parameter that varies
        # along time or does not broadcast to the columns stays on NumPy, as in compute
        columns = [
            _native_backend.per_column(parameter=cast(np.ndarray, item), values=block)
            for item in (probability_of_zero, loc, scale, shape)
        ]
        if all(column is not None for column in columns):
            p0_columns, loc_columns, scale_columns, shape_columns = columns
            return kernel(
                values=_native_backend.as_columns(block),
                probabilities_of_zero=p0_columns,
                locs=loc_columns,
                scales=scale_columns,
                shapes=shape_columns,
                distribution=distribution,
            ).reshape(block.shape)
    # a masked quantile or parameter is missing, as a masked observation is to the fit
    p0: np.ndarray
    x, p0, loc, scale, shape = (
        np.ma.filled(np.ma.asarray(item, dtype=float), np.nan) for item in (x, probability_of_zero, loc, scale, shape)
    )
    p0 = np.where((p0 >= 0.0) & (p0 <= 1.0), p0, np.nan)
    usable = np.isfinite(loc) & np.isfinite(scale) & np.isfinite(shape) & (scale > 0.0)
    continuous = cdf(x, loc, np.where(usable, scale, np.nan), shape)
    # without a usable fit there is no F(0) to add to the point mass
    continuous = np.where((x == 0.0) & np.isnan(continuous), 0.0, continuous)  # NOSONAR (S1244) exact zero
    mixed = np.where(p0 == 1.0, 1.0, p0 + (1.0 - p0) * continuous)  # NOSONAR (S1244) all-zero series
    mixed = np.where(x < 0.0, 0.0, mixed)
    return cast("_FloatResult", np.where(np.isnan(x) | np.isnan(p0), np.nan, mixed)[()])


def _glo_unrefined(l1: ArrayLike, l2: ArrayLike, t3: ArrayLike) -> _Parameters:
    """
    The GLO estimate behind fit_glo() and fit_glo_spatial(): pelglo with a negligible shape zeroed.

    SPEI outputs and the Rust kernel's parity rest on it, so both backends must move to
    :func:`pelglo` together.
    """
    xi, alpha, k = pelglo(l1, l2, t3)
    zero = np.abs(k) <= _GLO_FIT_ZERO_SHAPE_LIMIT
    return np.where(zero, l1, xi)[()], np.where(zero, l2, alpha)[()], np.where(zero, 0.0, k)[()]


def _fit_series(
    timeseries: np.ndarray,
    estimator: _Estimator,
    distribution: str,
    shape_name: str,
    remedy: str,
    require_finite: bool = False,
) -> dict[str, float]:
    """Fit one series, raising ValueError for a sample that has no valid L-moments."""
    timeseries = np.asanyarray(timeseries)
    if timeseries.ndim != 1:
        raise ValueError(f"Expected one-dimensional timeseries, got shape {timeseries.shape}")
    count, l1, l2, t3 = _raw_moments(timeseries)
    if count < MIN_VALUES_FOR_LMOMENTS:
        message = (
            "Insufficient number of values to perform sample L-moments estimation: "
            f"{count} non-NaN values found (minimum {MIN_VALUES_FOR_LMOMENTS} required).{remedy}"
        )
        _logger.warning(message)
        raise ValueError(message)

    loc, scale, shape = estimator(l1, l2, t3)
    # an infinite observation gives non-finite moments
    invalid = not np.isfinite([l1, l2, t3]).all() or l2 <= 0.0 or abs(t3) >= 1.0
    # an underflowed scale is no more usable than a non-finite one
    unfit = not np.isfinite([loc, scale, shape]).all() or scale <= 0.0
    if invalid or (require_finite and unfit):
        message = f"Unable to calculate {distribution} parameters due to invalid L-moments"
        _logger.error(message)
        raise ValueError(message)
    return {"loc": float(loc), "scale": float(scale), shape_name: float(shape)}


def _fit_cells(values: np.ndarray, estimator: _Estimator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit every column, zeroing the parameters of a column that cannot be fitted."""
    count, l1, l2, t3 = _raw_moments(values)
    loc, scale, shape = estimator(l1, l2, np.where(count >= MIN_VALUES_FOR_LMOMENTS, t3, np.nan))
    valid = np.isfinite(loc) & np.isfinite(scale) & (scale > 0.0) & np.isfinite(shape)
    return np.where(valid, loc, 0.0), np.where(valid, scale, 0.0), np.where(valid, shape, 0.0), np.asarray(valid)


_PEARSON_REMEDY = (
    " This commonly occurs in dry regions with extensive zero precipitation."
    " Consider using Gamma distribution instead of Pearson Type III for such areas."
)


def fit(timeseries: np.ndarray) -> dict[str, float]:
    """
    Pearson type III L-moment fit of a series.

    The estimate is :func:`pelpe3`, so abs(t3) <= 1e-8 is fitted as normal.

    :param timeseries: 1-D observations; NaN and masked values are ignored
    :return: ``loc`` (mean), ``scale`` (standard deviation) and ``skew``
    :raises ValueError: input is not one-dimensional, fewer than four values,
        non-finite moments, l2 <= 0, or abs(t3) >= 1
    """
    return _fit_series(timeseries, pelpe3, "Pearson Type III", "skew", _PEARSON_REMEDY)


def fit_spatial(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Pearson type III L-moment fit of every column, estimated as :func:`fit` does.

    :param values: observations shaped (time, ``*cells``)
    :return: mean, standard deviation, skewness and validity, each shaped ``cells``;
        parameters are zero where invalid
    """
    return _fit_cells(values, pelpe3)


def fit_glo(timeseries: np.ndarray) -> dict[str, float]:
    """
    Generalized logistic L-moment fit of a series.

    Unlike :func:`pelglo`, abs(t3) <= 1e-6 is fitted as the plain logistic (``shape`` 0).

    :param timeseries: 1-D observations; NaN and masked values are ignored
    :return: ``loc``, ``scale`` and ``shape`` (Hosking's k)
    :raises ValueError: input is not one-dimensional, fewer than four values,
        non-finite moments, l2 <= 0, or abs(t3) >= 1
    """
    return _fit_series(timeseries, _glo_unrefined, "log-logistic", "shape", _PEARSON_REMEDY)


def fit_glo_spatial(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generalized logistic L-moment fit of every column, estimated as :func:`fit_glo` does.

    :param values: observations shaped (time, ``*cells``)
    :return: location, scale, shape and validity, each shaped ``cells``;
        parameters are zero where invalid
    """
    return _fit_cells(values, _glo_unrefined)


def fit_gev(timeseries: np.ndarray) -> dict[str, float]:
    """
    Generalized extreme-value L-moment fit of a series.

    :param timeseries: 1-D observations; NaN and masked values are ignored
    :return: ``loc``, ``scale`` and ``shape`` (Hosking's k)
    :raises ValueError: input is not one-dimensional, fewer than four values,
        non-finite moments, l2 <= 0, abs(t3) >= 1, or a non-finite or non-positive scale
    """
    return _fit_series(timeseries, pelgev, "GEV", "shape", "", require_finite=True)


def fit_gev_spatial(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generalized extreme-value L-moment fit of every column.

    :param values: observations shaped (time, ``*cells``)
    :return: location, scale, shape and validity, each shaped ``cells``;
        parameters are zero where invalid
    """
    return _fit_cells(values, pelgev)
