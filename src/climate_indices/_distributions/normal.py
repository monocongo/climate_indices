"""The normal distribution family, as SPAI uses it (#1834).

Owns the maximum-likelihood fit of every column of a block, the continuous CDF and the log-density. SPAI is the
only index that fits a normal, to its pooled anomalies, so the family builds no ``compute`` fit: its table entry
carries this math and nothing that standardizes (``Family.builds_fit`` is False). The zero-skew fall back of
Pearson Type III reuses :func:`fit_columns`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import scipy.stats

__all__ = ["cdf", "fit_columns", "logpdf"]


def fit_columns(pooled: np.ndarray) -> dict[str, np.ndarray]:
    """Maximum-likelihood normal parameters of every column of ``pooled``.

    :param pooled: values shaped (samples, cells), NaN where missing
    :return: ``loc`` and ``scale``, one value per column
    """
    valid = ~np.isnan(pooled)
    counts = np.count_nonzero(valid, axis=0)
    loc = np.where(valid, pooled, 0.0).sum(axis=0) / counts
    scale = np.sqrt((np.where(valid, pooled - loc, 0.0) ** 2).sum(axis=0) / counts)
    return {"loc": loc, "scale": scale}


def cdf(values: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    """Normal CDF, NaN where a parameter or a value is. SciPy runs under the caller's NumPy error policy."""
    result: np.ndarray = scipy.stats.norm.cdf(values, loc=parameters["loc"], scale=parameters["scale"])
    return result


def logpdf(values: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    """Normal log-density."""
    with np.errstate(all="ignore"):
        density: np.ndarray = scipy.stats.norm.logpdf(values, loc=parameters["loc"], scale=parameters["scale"])
    return density
