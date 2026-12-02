"""Method positions to spei (Vonk) 0.8.3 arguments (REFIMPL-14, issue 1616).

Standard library only, so the offline tests can import it without spei. The rows follow the axis ids
of method_spec.schema.json; the readings of what spei fixes are those of the `spei` entries of
method-matrix.json (spei 0.8.3, ``src/spei/si.py``, ``dist.py`` and ``utils.py``).

One rule decides what happens to a requested position. If spei takes the axis as an argument, the
token is turned into that argument, and a token with no spei equivalent is an error. If spei fixes the
axis, the effective method states what spei does whatever was requested, and the driver's
``diff_method`` warns about the difference. The adapter calls the public ``spei.spi`` and ``spei.spei``,
which fix the estimator at maximum likelihood; the method of moments is reachable only through the
``SI`` class, which the adapter does not use.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402


class Row(NamedTuple):
    status: str  # "argument": the position selects it; "fixed": spei cannot honour another position
    spei_argument: str
    note: str


# The table in README.md is these rows; a test keeps the two identical.
MAPPING: dict[str, Row] = {
    "accumulation": Row(
        "fixed", "timescale", "rolling sum over `scale` series steps; a window holding a missing value is dropped"
    ),
    "scale": Row("argument", "timescale", "months; the adapter takes monthly series"),
    "calendar_grouping": Row("fixed", "fit_freq", "calendar month, because the adapter passes fit_freq='MS'"),
    "calibration_period": Row("fixed", "none", "the fit uses the whole series; the span of the data is reported"),
    "distribution": Row("argument", "dist", "gamma, fisk, lognorm"),
    "estimator": Row("fixed", "none", "ml: spei's spi and spei fit by scipy maximum likelihood"),
    "location_offset": Row("fixed", "none", "fitted: scipy's fit leaves the location free, for gamma too"),
    "zero_handling": Row(
        "argument",
        "prob_zero",
        "mass_n0_over_n sets prob_zero=True and none sets False; zeros stay in the fit either way",
    ),
    "plotting_position": Row("fixed", "none", "parametric fit"),
    "inverse_normal": Row("fixed", "none", "scipy norm ppf"),
    "output_bound": Row("fixed", "none", "none: a CDF of 0 or 1 gives an infinite value"),
    "missing_data_minimum_sample": Row(
        "fixed", "none", "a window holding a missing value is dropped; no minimum sample for the fit"
    ),
    "fit_failure": Row("fixed", "none", "not handled: scipy's error stops the run, and no series is written"),
}

# spei's fixed behaviour, as reported in the effective method of both indices.
_FIXED = {
    "accumulation": "sum",
    "calendar_grouping": "calendar_month",
    "estimator": "ml",
    "location_offset": "fitted",
    "plotting_position": "not_applicable",
    "inverse_normal": "exact",
    "output_bound": "none",
    "missing_data_minimum_sample": "nan_window_dropped_no_minimum",
    "fit_failure": "error_propagates",
}

DISTRIBUTIONS = ("gamma", "fisk", "lognorm")
_ZERO_HANDLING = {"mass_n0_over_n": True, "none": False}
# prob_zero=True puts the mass n0 / n on the CDF but leaves the zeros in the data the fit sees
_ZERO_EFFECTIVE = {True: "mass_n0_over_n_zeros_in_fit", False: "none"}
_INDEX_INPUTS = {"spi": ("precip",), "spei": ("precip", "pet")}
# spei's own defaults: spi() has prob_zero=True and spei() False
_DEFAULT_ZERO_HANDLING = {"spi": "mass_n0_over_n", "spei": "none"}


def _required(positions: Mapping[str, Any], key: str) -> Any:
    if key not in positions:
        raise contract.ContractError(f"spei: the request has no {key!r} position")
    return positions[key]


def _choice(value: Any, choices: Collection[str], key: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise contract.ContractError(f"spei: {key} {value!r} is not one of {sorted(choices)}")
    return value


def check_inputs(index: str, times: Mapping[str, Sequence[str]], units: Mapping[str, Any]) -> Sequence[str]:
    """Require the inputs the index takes on one monthly axis, and one declared unit for a water budget.

    Returns the shared time labels.
    """
    needed = _INDEX_INPUTS[index]
    if sorted(times) != sorted(needed):
        raise contract.ContractError(f"spei: {index} takes the inputs {needed}, not {sorted(times)}")
    first, *others = times.values()
    if any(labels != first for labels in others):
        raise contract.ContractError("spei: the input series do not share one time axis")
    contract.require_consecutive_months(first)
    if index == "spei" and (units["precip"] is None or units["precip"] != units["pet"]):
        raise contract.ContractError(f"spei: precip and pet must declare the same units, not {dict(units)}")
    return first


def record_period(times: Sequence[str]) -> str:
    """``YYYY/YYYY`` for the span of whole years the fit used; to the month when the record is not whole years."""
    start, end = times[0], times[-1]
    if start[5:7] == "01" and end[5:7] == "12":
        return f"{start[:4]}/{end[:4]}"
    return f"{start[:7]}/{end[:7]}"


def _accumulations(values: Sequence[float], scale: int) -> list[float]:
    """The rolling sum spei takes: NaN until the window fills, and NaN propagates."""
    return [math.nan] * min(scale - 1, len(values)) + [
        sum(values[i - scale + 1 : i + 1]) for i in range(scale - 1, len(values))
    ]


def standardized_notes(times: Sequence[str], values: Sequence[float], scale: int) -> list[str]:
    """Warnings for what spei does silently with these data. ``values`` are SPEI's water budgets.

    A calendar month whose accumulations are all equal has no distribution to fit. spei does not
    refuse it: a gamma fit stops with ``FitError`` (so no result is written), and the other
    distributions return a degenerate fit, which scores a constant 0 as infinite when the zero mass is on.
    """
    sums = _accumulations(values, scale)
    found: dict[str, set[float]] = {}
    count: dict[str, int] = {}
    for label, total in zip(times, sums, strict=True):
        if math.isfinite(total):
            found.setdefault(label[5:7], set()).add(total)
            count[label[5:7]] = count.get(label[5:7], 0) + 1
    constant = sorted(month for month, distinct in found.items() if len(distinct) == 1 and count[month] > 1)
    if not constant:
        return []
    return [
        f"calendar month(s) {', '.join(constant)}: every accumulation is the same, so spei's fit there is degenerate "
        "(gamma stops with FitError; the other distributions return a value, infinite for a constant 0 with the zero mass)"
    ]


def infinite_note(count: int) -> list[str]:
    """The warning for steps spei scores as infinite, or none when there are none."""
    if count == 0:
        return []
    return [f"{count} step(s) are infinite: spei applies no bound, and a CDF of 0 or 1 gives an infinite value"]


def standardized_call(index: str, positions: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the keyword arguments for ``spei.spi`` or ``spei.spei`` and the effective method they amount to.

    ``dist`` is the name of a ``scipy.stats`` distribution. The effective method has no
    ``calibration_period``: the caller reports the span of the record the fit used.
    """
    _choice(index, _INDEX_INPUTS, "index")
    scale = _required(positions, "scale")
    if type(scale) is not int or scale < 1:
        raise contract.ContractError(f"spei: scale must be a positive integer, not {scale!r}")
    distribution = _choice(_required(positions, "distribution"), DISTRIBUTIONS, "distribution")
    zero_handling = _choice(
        positions.get("zero_handling", _DEFAULT_ZERO_HANDLING[index]), _ZERO_HANDLING, "zero_handling"
    )
    prob_zero = _ZERO_HANDLING[zero_handling]
    kwargs = {"timescale": scale, "dist": distribution, "prob_zero": prob_zero, "fit_freq": "MS"}
    effective = {
        **_FIXED,
        "scale": scale,
        "distribution": distribution,
        "zero_handling": _ZERO_EFFECTIVE[prob_zero],
    }
    return kwargs, effective
