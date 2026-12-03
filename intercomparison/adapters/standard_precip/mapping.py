"""Method positions to standard_precip 2.0.0 arguments (REFIMPL-14, issue 1616).

Standard library only, so the offline tests can import it without standard_precip. The rows follow the
axis ids of method_spec.schema.json; the readings of what standard_precip fixes are those of the
`standard_precip` entries of method-matrix.json (standard-precip 2.0.0 ``base_sp.py`` and
``_distributions.py``, with ``lmoments3`` 1.0.8 for the L-moment fits).

One rule decides what happens to a requested position. If standard_precip takes the axis as an argument,
the token is turned into that argument, and a token with no standard_precip equivalent is an error. If it
fixes the axis, the effective method states what standard_precip does whatever was requested, and the
driver's ``diff_method`` warns about the difference.

Only the (distribution, estimator) pairs of ``_FITS`` are accepted. The package registers more, but
these are the pairs this adapter has run; the others are refused rather than guessed at.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402


class Row(NamedTuple):
    status: str  # "argument": the position selects it; "fixed": standard_precip cannot honour another position
    standard_precip_argument: str
    note: str


# The table in README.md is these rows; a test keeps the two identical.
MAPPING: dict[str, Row] = {
    "accumulation": Row("fixed", "scale", "rolling sum over `scale` rows; a missing value in the window gives NaN"),
    "scale": Row("argument", "scale", "months"),
    "calendar_grouping": Row("fixed", "freq", "calendar month, because the adapter passes freq='M'"),
    "calibration_period": Row(
        "argument",
        "baseline_start, baseline_end",
        "whole years, inclusive, optional (default the whole record); every row is standardised against the fit",
    ),
    "distribution": Row("argument", "dist_type", "gamma (gam), pearson3 (pe3), log_logistic (glo)"),
    "estimator": Row("argument", "fit_type", "ub_pwm (lmom, Hosking's L-moments), ml (mle, gamma only)"),
    "location_offset": Row("fixed", "none", "gamma: fixed_0; pearson3 and log_logistic: fitted"),
    "zero_handling": Row(
        "fixed",
        "none",
        "zeros leave the fit of gamma and pearson3, which score n0 / n + (1 - n0 / n) F(0) with F the fitted CDF "
        "(F(0) is 0 for gamma, positive for a pearson3 fit with support below 0); log_logistic: no zero mass",
    ),
    "plotting_position": Row("fixed", "none", "parametric fit"),
    "inverse_normal": Row("fixed", "none", "scipy norm ppf"),
    "output_bound": Row(
        "fixed",
        "none",
        "the CDF is clipped to [1e-16, 1 - 1e-16]: -8.222 and +8.210; lmoments3's log_logistic declares unbounded support, "
        "but its CDF is NaN beyond the fitted bound, so such a value is NaN, not clipped",
    ),
    "missing_data_minimum_sample": Row(
        "fixed", "none", "rows with a missing value leave the fit; a fit needs 4 values, counted after zeros leave"
    ),
    "fit_failure": Row("fixed", "none", "a group that cannot be fitted is NaN, with one warning per column"),
}

# standard_precip's fixed behaviour, as reported in the effective method of both indices.
_FIXED = {
    "accumulation": "sum",
    "calendar_grouping": "calendar_month",
    "plotting_position": "not_applicable",
    "inverse_normal": "exact",
    "missing_data_minimum_sample": "nan_rows_dropped_fit_needs_4",
    "fit_failure": "nan_group_warned",
}

# (distribution token, estimator token) -> (dist_type, fit_type)
_FITS = {
    ("gamma", "ub_pwm"): ("gam", "lmom"),
    ("gamma", "ml"): ("gam", "mle"),
    ("pearson3", "ub_pwm"): ("pe3", "lmom"),
    ("log_logistic", "ub_pwm"): ("glo", "lmom"),
}
# per distribution: what standard_precip applies for the location, the zeros and the bound of the index
_BY_DISTRIBUTION = {
    "gamma": {"location_offset": "fixed_0", "zero_handling": "mass_n0_over_n", "output_bound": "clip_cdf_1e-16"},
    # a zero scores n0 / n + (1 - n0 / n) F(0): F(0) is positive when the fit has support below 0
    "pearson3": {
        "location_offset": "fitted",
        "zero_handling": "mass_n0_over_n_plus_fitted_cdf_at_zero",
        "output_bound": "clip_cdf_1e-16",
    },
    # lmoments3's generalized logistic declares unbounded support: beyond the fitted bound the CDF is NaN
    "log_logistic": {
        "location_offset": "fitted",
        "zero_handling": "none",
        "output_bound": "clip_cdf_1e-16_nan_outside_support",
    },
}
_INDEX_INPUTS = {"spi": ("precip",), "spei": ("precip", "pet")}


def _required(positions: Mapping[str, Any], key: str) -> Any:
    if key not in positions:
        raise contract.ContractError(f"standard_precip: the request has no {key!r} position")
    return positions[key]


def _choice(value: Any, choices: Collection[str], key: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise contract.ContractError(f"standard_precip: {key} {value!r} is not one of {sorted(choices)}")
    return value


def check_inputs(index: str, times: Mapping[str, Sequence[str]], units: Mapping[str, Any]) -> Sequence[str]:
    """Require the inputs the index takes on one monthly axis, and one declared unit for a water budget.

    Returns the shared time labels.
    """
    needed = _INDEX_INPUTS[index]
    if sorted(times) != sorted(needed):
        raise contract.ContractError(f"standard_precip: {index} takes the inputs {needed}, not {sorted(times)}")
    first, *others = times.values()
    if any(labels != first for labels in others):
        raise contract.ContractError("standard_precip: the input series do not share one time axis")
    contract.require_consecutive_months(first)
    if index == "spei":
        precip_units = units["precip"]
        if not isinstance(precip_units, str) or not precip_units.strip() or precip_units != units["pet"]:
            raise contract.ContractError(
                f"standard_precip: precip and pet must declare the same units, not {dict(units)}"
            )
    return first


def applied_period(times: Sequence[str]) -> str:
    """``YYYY/YYYY`` for a span of whole years; to the month when it does not start in January and end in December."""
    start, end = times[0], times[-1]
    if start[5:7] == "01" and end[5:7] == "12":
        return f"{start[:4]}/{end[:4]}"
    return f"{start[:7]}/{end[:7]}"


def _baseline(period: Any, times: Sequence[str]) -> tuple[int, int, str]:
    """The years of a ``YYYY/YYYY`` calibration period and the span of the data inside them."""
    found = re.fullmatch(r"(\d{4})/(\d{4})", period, re.ASCII) if isinstance(period, str) else None
    if found is None or not "0000" < found[1] <= found[2]:
        raise contract.ContractError(
            f"standard_precip: calibration_period must be 'YYYY/YYYY' with positive years in order, not {period!r}"
        )
    first, last = int(found[1]), int(found[2])
    inside = [label for label in times if first <= int(label[:4]) <= last]
    if not inside:
        raise contract.ContractError(f"standard_precip: calibration_period {period!r} shares no month with the data")
    return first, last, applied_period(inside)


def standardized_notes(index: str, distribution: str) -> list[str]:
    """Warnings for a request standard_precip documents as inappropriate but runs.

    Its SPEI documentation rules out the distributions of positive support, gamma and Pearson III, for a water
    balance, which takes negative values; it recommends the log-logistic with L-moments.
    """
    if index == "spei" and distribution in ("gamma", "pearson3"):
        return [
            f"spei with {distribution}: standard_precip's SPEI documentation calls distributions of positive "
            "support inappropriate for a water balance, which takes negative values"
        ]
    return []


def unscored_note(count: int) -> list[str]:
    """The warning for steps whose accumulation is finite and whose index is NaN, or none when there are none.

    standard_precip gives NaN to a calendar month it cannot fit (and warns once per column), and, for
    log_logistic, to a value outside the support of its fit, which it does not warn about.
    """
    if count == 0:
        return []
    return [
        f"{count} step(s) have a finite accumulation and a NaN index: a calendar month standard_precip could not "
        "fit, or (log_logistic) a value outside the support of the fit"
    ]


def standardized_call(
    index: str, positions: Mapping[str, Any], times: Sequence[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the keyword arguments for ``calculate`` and the effective method they amount to.

    ``times`` are the labels of the series, which decide the span the baseline covers. Without a
    ``calibration_period`` the whole record is the baseline.
    """
    _choice(index, _INDEX_INPUTS, "index")
    scale = _required(positions, "scale")
    if type(scale) is not int or scale < 1:
        raise contract.ContractError(f"standard_precip: scale must be a positive integer, not {scale!r}")
    distribution = _choice(_required(positions, "distribution"), _BY_DISTRIBUTION, "distribution")
    estimator = _choice(_required(positions, "estimator"), ("ub_pwm", "ml"), "estimator")
    if (distribution, estimator) not in _FITS:
        raise contract.ContractError(
            f"standard_precip: {distribution} with {estimator} is not run by this adapter; "
            f"the pairs are {sorted(_FITS)}"
        )
    dist_type, fit_type = _FITS[(distribution, estimator)]
    kwargs: dict[str, Any] = {"scale": scale, "dist_type": dist_type, "fit_type": fit_type, "freq": "M"}
    if "calibration_period" in positions:
        kwargs["baseline_start"], kwargs["baseline_end"], period = _baseline(positions["calibration_period"], times)
    else:
        period = applied_period(times)
    effective = {
        **_FIXED,
        **_BY_DISTRIBUTION[distribution],
        "scale": scale,
        "distribution": distribution,
        "estimator": estimator,
        "calibration_period": period,
    }
    return kwargs, effective
