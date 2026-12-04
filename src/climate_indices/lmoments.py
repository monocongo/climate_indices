"""Sample L-moments and L-moment parameter estimates for the GLO, GEV and Pearson III distributions.

Provenance: a clean-room implementation of the equations in J. R. M. Hosking and
J. R. Wallis, *Regional Frequency Analysis: An Approach Based on L-Moments*
(Cambridge University Press, 1997), Appendix A, in the sections on the
generalized logistic, generalized extreme-value and Pearson type III
distributions. No GPL source was consulted.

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
from typing import cast

import numpy as np
from scipy import special, stats
from scipy.optimize import elementwise

__all__ = [
    "MIN_VALUES_FOR_LMOMENTS",
    "cdfgev",
    "cdfglo",
    "cdfpe3",
    "fit",
    "fit_gev",
    "fit_gev_spatial",
    "fit_glo",
    "fit_glo_spatial",
    "fit_spatial",
    "pelgev",
    "pelglo",
    "pelpe3",
    "samlmu",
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
# the cutoff of fit() and fit_spatial(), whose outputs predate the refined shape
_PE3_FIT_NORMAL_LIMIT = 1e-6
# |k| at or below which fit_glo() and fit_glo_spatial() return the plain logistic, the
# cutoff the log-logistic transforms and the Rust fitter apply
_GLO_FIT_ZERO_SHAPE_LIMIT = 1e-6
# gamma shape from which the large-shape expansion replaces the incomplete-beta root: there the
# expansion is good to 1e-12 and scipy.special.betainc is not
_PE3_ASYMPTOTIC_SHAPE = 1000.0

_Estimator = Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


def _raw_moments(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample size, l1, l2 and t3 along axis 0, without screening degenerate samples."""
    data: np.ndarray = np.ma.filled(np.ma.asarray(values, dtype=float), np.nan)
    # time goes last and contiguous, and one rank at a time is accumulated across every cell:
    # each cell then sums in the same order as the single-series fit and the Rust kernel, so
    # a block and a series agree to the bit and near-constant samples keep native parity
    ordered = np.sort(np.ascontiguousarray(np.moveaxis(data, 0, -1)), axis=-1)  # NaNs sort last
    count = np.count_nonzero(~np.isnan(ordered), axis=-1, keepdims=True)
    rank = np.arange(ordered.shape[-1], dtype=float)
    in_sample = rank < count

    sums = np.zeros(ordered.shape[:-1] + (3,))
    with np.errstate(all="ignore"):
        for index in range(ordered.shape[-1]):
            value = np.where(in_sample[..., index], ordered[..., index], 0.0)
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
        if ordered.shape[-1]:
            highest = np.take_along_axis(ordered, np.maximum(count - 1, 0), axis=-1)[..., 0]
            l2 = np.where(ordered[..., 0] == highest, 0.0, l2)
    return count[..., 0], sums[..., 0], l2, t3


def samlmu(values: np.ndarray) -> np.ndarray:
    """
    Sample L-moments of each column, from unbiased probability-weighted moments.

    :param values: observations along axis 0, shaped (time,) or (time, ``*cells``);
        NaN and masked observations are ignored column by column
    :return: array shaped (3, ``*cells``) holding l1, l2 and the L-skewness t3; all three
        are NaN for a column with fewer than four values, with non-finite moments, or with l2 <= 0
    """
    count, l1, l2, t3 = _raw_moments(values)
    # an infinite observation, or a moment that overflowed, is not a usable sample
    finite = np.isfinite(l1) & np.isfinite(l2) & np.isfinite(t3)
    degenerate = (count < MIN_VALUES_FOR_LMOMENTS) | ~(l2 > 0.0) | ~finite
    return np.where(degenerate, np.nan, np.stack([l1, l2, t3]))


def _screen(l1: np.ndarray, l2: np.ndarray, t3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Broadcast the L-moments, replacing every unusable set (l2 <= 0 or abs(t3) >= 1) with NaN."""
    l1, l2, t3 = np.broadcast_arrays(np.asarray(l1, float), np.asarray(l2, float), np.asarray(t3, float))
    valid = np.isfinite(l1) & np.isfinite(l2) & (l2 > 0.0) & (np.abs(t3) < 1.0)
    return np.where(valid, l1, np.nan), np.where(valid, l2, np.nan), np.where(valid, t3, np.nan)


def pelglo(l1: np.ndarray, l2: np.ndarray, t3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        alpha = l2 * np.sinc(k)  # sin(k pi) / (k pi)
        # 1/k - pi / sin(k pi) cancels for small k; its Laurent series does not
        angle = np.pi * k
        series = -np.pi * (angle / 6.0 + 7.0 * angle**3 / 360.0 + 31.0 * angle**5 / 15120.0)
        direct = 1.0 / k - np.pi / np.sin(angle)
        xi = l1 - alpha * np.where(np.abs(k) < _GLO_SERIES_LIMIT, series, direct)
    return xi[()], alpha[()], k[()]


def _gev_shape(t3: np.ndarray) -> np.ndarray:
    """Solve (1 - 3**-k) / (1 - 2**-k) = (3 + t3) / 2 for k > -1 by Newton-Raphson; NaN passes through."""
    c = 2.0 / (3.0 + t3) - _LN2 / _LN3
    k = 7.8590 * c + 2.9554 * c**2
    target = (3.0 + t3) / 2.0
    # the ratio is convex and decreasing in k; near t3 = -1 it is flat and takes about 40 steps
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
        updated = np.maximum(k - (ratio - target) / (ratio * log_slope), (k - 1.0) / 2.0)
        # a cell at float noise of the root oscillates between two neighbors; freeze it there
        moved = (np.abs(updated - k) > 1e-15 * np.maximum(1.0, np.abs(k))) & (np.abs(ratio - target) > 1e-15)
        # a converged cell is frozen, so its result does not depend on the rest of the block
        k = np.where(active, updated, k)
        active = active & moved
        if not np.any(active):
            break
    return cast("np.ndarray", k)


def _gamma_term(k: np.ndarray) -> np.ndarray:
    """(1 - Gamma(1 + k)) / k, equal to the Euler constant at k = 0."""
    near_zero = np.abs(k) < _GAMMA_SERIES_LIMIT
    small = np.where(near_zero, k, 0.0)
    # ln Gamma(1 + k) / k = -euler + sum over n >= 2 of -zeta(n) (-k)**(n - 1) / n
    log_over_k = -np.euler_gamma - sum(special.zeta(n) * (-small) ** (n - 1) / n for n in range(2, 10))
    series = -log_over_k * special.exprel(small * log_over_k)
    away = np.where(near_zero, 1.0, k)
    return cast("np.ndarray", np.where(near_zero, series, (1.0 - special.gamma(1.0 + away)) / away))


def pelgev(l1: np.ndarray, l2: np.ndarray, t3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        # the cutoff is the Rust kernel's (crates/climate-indices/src/pearson.rs), so the
        # unrefined fit stays comparable with it across the branch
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
    shape = np.where(large, expansion, shape)
    solve = ~large & np.isfinite(shape)
    if solve.any():
        start = shape[solve]
        root = elementwise.find_root(
            lambda a, target: 6.0 * special.betainc(a, 2.0 * a, 1.0 / 3.0) - 3.0 - target,
            (0.9 * start, 1.1 * start),
            args=(np.asarray(abs_t3)[solve],),
        )
        # within a few ulps of abs_t3 = 1 rounding can hide the sign change; keep the start there
        shape[solve] = np.where(root.success, root.x, start)
    return shape


def _pe3_parameters(
    l1: np.ndarray,
    l2: np.ndarray,
    t3: np.ndarray,
    gamma_shape: Callable[[np.ndarray], np.ndarray],
    normal_limit: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pearson III parameters, given how to find the gamma shape and where to take the normal limit."""
    l1, l2, t3 = _screen(l1, l2, t3)
    normal = np.abs(t3) <= normal_limit
    shape = gamma_shape(np.where(normal, np.nan, np.abs(t3)))
    with np.errstate(all="ignore"):
        # poch(a, 1/2) = Gamma(a + 1/2) / Gamma(a), accurate where a difference of gammaln cancels
        sigma = l2 * np.sqrt(np.pi) * np.sqrt(shape) / special.poch(shape, 0.5)
        sigma = np.where(normal, np.sqrt(np.pi) * l2, sigma)
        gamma = np.where(normal, 0.0, np.sign(t3) * 2.0 / np.sqrt(shape))
    return l1[()], sigma[()], gamma[()]


def pelpe3(l1: np.ndarray, l2: np.ndarray, t3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pearson type III parameters from L-moments.

    :param l1: mean
    :param l2: L-scale
    :param t3: L-skewness
    :return: mean mu, standard deviation sigma and skewness gamma; NaN where l2 <= 0
        or abs(t3) >= 1
    """
    return _pe3_parameters(l1, l2, t3, _pe3_gamma_shape, _PE3_NORMAL_LIMIT)


def _reduced_variate(x: np.ndarray, xi: np.ndarray, alpha: np.ndarray, k: np.ndarray) -> np.ndarray:
    """-log(1 - k (x - xi) / alpha) / k, infinite outside the support; (x - xi) / alpha at k = 0."""
    x, xi, alpha, k = (np.asarray(item, float) for item in (x, xi, alpha, k))
    with np.errstate(all="ignore"):
        z = (x - xi) / np.where(alpha > 0.0, alpha, np.nan)
        # k == 0 is exact: the fits and transforms pass a literal zero shape
        return cast("np.ndarray", np.where(k == 0.0, z, -np.log1p(np.maximum(-k * z, -1.0)) / k))  # NOSONAR (S1244)


def cdfglo(x: np.ndarray, xi: np.ndarray, alpha: np.ndarray, k: np.ndarray) -> np.ndarray:
    """
    Generalized logistic cumulative distribution function.

    :param x: quantiles
    :param xi: location
    :param alpha: scale, positive
    :param k: shape
    :return: non-exceedance probabilities, 0 or 1 beyond the bound of the support
    """
    return cast("np.ndarray", special.expit(_reduced_variate(x, xi, alpha, k))[()])


def cdfgev(x: np.ndarray, xi: np.ndarray, alpha: np.ndarray, k: np.ndarray) -> np.ndarray:
    """
    Generalized extreme-value cumulative distribution function.

    :param x: quantiles
    :param xi: location
    :param alpha: scale, positive
    :param k: shape
    :return: non-exceedance probabilities, 0 or 1 beyond the bound of the support
    """
    with np.errstate(over="ignore"):
        return cast("np.ndarray", np.exp(-np.exp(-_reduced_variate(x, xi, alpha, k)))[()])


def cdfpe3(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """
    Pearson type III cumulative distribution function, evaluated by ``scipy.stats.pearson3``.

    :param x: quantiles
    :param mu: mean
    :param sigma: standard deviation, positive
    :param gamma: skewness; SciPy treats abs(gamma) below about 1.6e-5 as normal
    :return: non-exceedance probabilities
    """
    return np.asarray(stats.pearson3.cdf(x, gamma, loc=mu, scale=sigma))[()]


def _pe3_unrefined(l1: np.ndarray, l2: np.ndarray, t3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The Pearson III estimate behind fit() and fit_spatial(): the rational shape, without refinement.

    SPI and SPEI outputs and the Rust kernel's parity rest on it; #1745 moves both
    backends to :func:`pelpe3` together.
    """
    return _pe3_parameters(l1, l2, t3, _pe3_start_shape, _PE3_FIT_NORMAL_LIMIT)


def _glo_unrefined(l1: np.ndarray, l2: np.ndarray, t3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The GLO estimate behind fit_glo() and fit_glo_spatial(): pelglo with a negligible shape zeroed.

    SPEI outputs and the Rust kernel's parity rest on it; #1745 moves both backends to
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
    loc, scale, shape = estimator(*samlmu(values))
    valid = np.isfinite(loc) & np.isfinite(scale) & (scale > 0.0) & np.isfinite(shape)
    return np.where(valid, loc, 0.0), np.where(valid, scale, 0.0), np.where(valid, shape, 0.0), np.asarray(valid)


_PEARSON_REMEDY = (
    " This commonly occurs in dry regions with extensive zero precipitation."
    " Consider using Gamma distribution instead of Pearson Type III for such areas."
)


def fit(timeseries: np.ndarray) -> dict[str, float]:
    """
    Pearson type III L-moment fit of a series.

    Unlike :func:`pelpe3`, the gamma shape is left at its rational approximation (skewness
    within about 1.5e-5, relative) and abs(t3) <= 1e-6 is fitted as normal.

    :param timeseries: 1-D observations; NaN and masked values are ignored
    :return: ``loc`` (mean), ``scale`` (standard deviation) and ``skew``
    :raises ValueError: fewer than four values, non-finite moments, l2 <= 0, or abs(t3) >= 1
    """
    return _fit_series(timeseries, _pe3_unrefined, "Pearson Type III", "skew", _PEARSON_REMEDY)


def fit_spatial(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Pearson type III L-moment fit of every column, estimated as :func:`fit` does.

    :param values: observations shaped (time, ``*cells``)
    :return: mean, standard deviation, skewness and validity, each shaped ``cells``;
        parameters are zero where invalid
    """
    return _fit_cells(values, _pe3_unrefined)


def fit_glo(timeseries: np.ndarray) -> dict[str, float]:
    """
    Generalized logistic L-moment fit of a series.

    Unlike :func:`pelglo`, abs(t3) <= 1e-6 is fitted as the plain logistic (``shape`` 0).

    :param timeseries: 1-D observations; NaN and masked values are ignored
    :return: ``loc``, ``scale`` and ``shape`` (Hosking's k)
    :raises ValueError: fewer than four values, non-finite moments, l2 <= 0, or abs(t3) >= 1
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
    :raises ValueError: fewer than four values, non-finite moments, l2 <= 0, abs(t3) >= 1, or a
        non-finite or non-positive scale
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
