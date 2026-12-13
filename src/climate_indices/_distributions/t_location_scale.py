"""The Student's t location-scale distribution family, as SPAI uses it (#1834).

Owns the vectorized maximum-likelihood fit of every column of a block, the continuous CDF and the log-density.
SPAI is the only index that fits a t location-scale, to its pooled anomalies, so the family builds no ``compute``
fit: its table entry carries this math and nothing that standardizes (``Family.builds_fit`` is False).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import scipy.special
import scipy.stats

from climate_indices._distributions import normal
from climate_indices.logging_config import get_logger

__all__ = ["cdf", "fit_columns", "logpdf"]

_logger = get_logger(__name__)

# the t location-scale fit stops once no parameter (location, scale, log degrees of
# freedom) moves more than the tolerance in an iteration, or at the cap; the upper
# degrees-of-freedom bound is a normal distribution for every practical purpose
_T_FIT_TOLERANCE = 1e-6
_T_FIT_MAX_ITERATIONS = 200
_T_FIT_INITIAL_DF = 10.0
_T_FIT_LOG_DF_BOUNDS = (float(np.log(0.2)), float(np.log(1e4)))


def fit_columns(pooled: np.ndarray) -> dict[str, np.ndarray]:
    """Maximum-likelihood t location-scale parameters of every column of ``pooled``.

    A vectorized ECME iteration (Liu and Rubin, 1995) over every column at once: the EM
    updates of location and scale, then one Newton step on the log degrees of freedom
    of the observed log-likelihood. There is no loop over cells, unlike a per-cell
    ``scipy.stats.t.fit``; #1480 records the benchmark against it. Each column stops
    at its own convergence, so its fit does not depend on the other columns.

    :param pooled: values shaped (samples, cells), NaN where missing
    :return: ``df``, ``loc`` and ``scale``, one value per column
    """
    valid = ~np.isnan(pooled)
    counts = np.count_nonzero(valid, axis=0)
    values = np.where(valid, pooled, 0.0)
    start = normal.fit_columns(pooled)
    loc, variance = start["loc"], start["scale"] ** 2
    log_df = np.full(loc.shape, np.log(_T_FIT_INITIAL_DF))
    active = np.ones(loc.shape, dtype=bool)
    # shortcut: linear EM convergence, ~100-200 iterations on monsoon-like series; a joint
    # Newton step on all three parameters would cut that if gridded runs prove too slow
    for _ in range(_T_FIT_MAX_ITERATIONS):
        # only the columns still converging do sample-level work, so a block whose cells
        # converge at different iterations stops scanning the finished ones
        columns = np.flatnonzero(active)
        column_valid = valid[:, columns]
        column_values = values[:, columns]
        column_counts = counts[columns]
        column_loc = loc[columns]
        column_variance = variance[columns]
        column_log_df = log_df[columns]

        df = np.exp(column_log_df)
        weights = np.where(column_valid, (df + 1.0) / (df + (column_values - column_loc) ** 2 / column_variance), 0.0)
        new_loc = (weights * column_values).sum(axis=0) / weights.sum(axis=0)
        residuals = np.where(column_valid, column_values - new_loc, 0.0)
        new_variance = (weights * residuals**2).sum(axis=0) / column_counts

        # derivatives of the observed log-likelihood in df at the new location and scale
        squared = residuals**2 / new_variance
        ratio = squared / (df + squared)
        half = 0.5 * (df + 1.0) / df
        gradient = (
            0.5 * column_counts * (scipy.special.digamma((df + 1.0) / 2.0) - scipy.special.digamma(df / 2.0) - 1.0 / df)
            - 0.5 * np.log1p(squared / df).sum(axis=0)
            + half * ratio.sum(axis=0)
        )
        curvature = (
            0.25 * column_counts * (scipy.special.polygamma(1, (df + 1.0) / 2.0) - scipy.special.polygamma(1, df / 2.0))
            + 0.5 * column_counts / df**2
            + 0.5 * ratio.sum(axis=0) * (df - 1.0) / df**2
            - half * (squared / (df + squared) ** 2).sum(axis=0)
        )

        # a Newton step on log df where the log-likelihood is concave there, otherwise a
        # unit step uphill; at most one e-fold, so a flat likelihood cannot overshoot
        log_gradient = df * gradient
        log_curvature = df**2 * curvature + log_gradient
        with np.errstate(divide="ignore", invalid="ignore"):
            step = np.where(log_curvature < 0.0, -log_gradient / log_curvature, np.sign(log_gradient))
        new_log_df = np.clip(column_log_df + np.clip(step, -1.0, 1.0), *_T_FIT_LOG_DF_BOUNDS)

        # the location and scale changes are measured against the column's own scale, so
        # the test is invariant to the input's units; log df is already dimensionless
        column_scale = np.sqrt(column_variance)
        change = np.maximum(
            np.maximum(
                np.abs(new_loc - column_loc) / column_scale,
                np.abs(np.sqrt(new_variance) - column_scale) / column_scale,
            ),
            np.abs(new_log_df - column_log_df),
        )
        # a converged column keeps its parameters while the others iterate on
        loc[columns] = new_loc
        variance[columns] = new_variance
        log_df[columns] = new_log_df
        active[columns] = change >= _T_FIT_TOLERANCE
        if not active.any():
            break
    if active.any():
        # the iteration cap, not the tolerance, ended these fits; the parameters are still
        # the best estimate so far, so they are returned rather than discarded
        _logger.bind(
            from_distribution="t_location_scale",
            reason="iteration cap",
            context="SPAI computation",
            failure_count=int(np.count_nonzero(active)),
            total_count=int(active.size),
        ).warning("fit_not_converged")
    return {"df": np.exp(log_df), "loc": loc, "scale": np.sqrt(variance)}


def cdf(values: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    """Student's t location-scale CDF, NaN where a parameter or a value is. SciPy runs under the caller's NumPy error policy."""
    result: np.ndarray = scipy.stats.t.cdf(values, parameters["df"], loc=parameters["loc"], scale=parameters["scale"])
    return result


def logpdf(values: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    """Student's t location-scale log-density."""
    with np.errstate(all="ignore"):
        density: np.ndarray = scipy.stats.t.logpdf(
            values, parameters["df"], loc=parameters["loc"], scale=parameters["scale"]
        )
    return density
