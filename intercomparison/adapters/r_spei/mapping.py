"""Method positions to R `SPEI` 1.8.1 arguments, for SPI, SPEI and PET (REFIMPL-13, issue 1615).

Standard library only, so the offline tests can import it without R or Docker. The rows follow the axis
ids of method_spec.schema.json; the readings of what SPEI fixes are those of the `r_spei` entries of
method-matrix.json (SPEI 1.8.1 `R/spei.R`).

One rule decides what happens to a requested position. If SPEI takes the axis as an argument, the token
is turned into that argument, and a token with no SPEI equivalent is an error. If SPEI fixes the axis, the
effective method states what SPEI does whatever was requested, and the driver's ``diff_method`` warns
about the difference.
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
    status: str  # "argument": the position selects it; "fixed": SPEI cannot honour another position
    spei_argument: str
    note: str


# The table in README.md is these rows; a test keeps the two identical.
MAPPING: dict[str, Row] = {
    "accumulation": Row(
        "fixed", "kernel", "rectangular kernel: a plain sum over `scale`; the first scale-1 steps are NA"
    ),
    "scale": Row("argument", "scale", "months"),
    "calendar_grouping": Row("fixed", "none", "calendar month, from the ts frequency 12 and the first label"),
    "calibration_period": Row(
        "argument",
        "ref.start, ref.end",
        "January of the first year to December of the last, narrowed to the data; the effective method reports that span",
    ),
    "distribution": Row("argument", "distribution", "gamma, pearson3, log_logistic"),
    "estimator": Row(
        "argument", "fit", "ub_pwm, pp_pwm, ml (log_logistic only); only ub_pwm returns values (README.md)"
    ),
    "location_offset": Row("fixed", "none", "gamma has two parameters; pearson3 and log_logistic fit a location"),
    "zero_handling": Row(
        "fixed",
        "none",
        "gamma and pearson3 fit the positive values and never apply p0 (README.md); log_logistic has none",
    ),
    "plotting_position": Row(
        "fixed", "none", "parametric fit; SPEI means pp_pwm to use a = -0.35, which never takes effect (README.md)"
    ),
    "inverse_normal": Row("fixed", "none", "qnorm"),
    "output_bound": Row("fixed", "none", "none: a CDF of 0 or 1 gives -Inf or Inf"),
    "missing_data_minimum_sample": Row(
        "fixed",
        "na.rm",
        "na.rm=TRUE: a missing value makes its window NA, dropped from the fit; a fit needs 4 reference values",
    ),
    "fit_failure": Row("fixed", "none", "an invalid L-moment set or a constant series is NA, silently"),
    "pet_method": Row("argument", "thornthwaite, hargreaves", "TW48; HG85; DA02 is hargreaves with Pre"),
    "latitude": Row("argument", "lat", "degrees north"),
}

_DISTRIBUTIONS = {"gamma": "Gamma", "pearson3": "PearsonIII", "log_logistic": "log-Logistic"}
_ESTIMATORS = {"ub_pwm": "ub-pwm", "pp_pwm": "pp-pwm", "ml": "max-lik"}
_INDEX_INPUTS = {"spi": ("precip",), "spei": ("precip", "pet")}
_UNIT_FREE_NOTE = "spei: precip and pet must declare the same units, not {units}"
# PET method token -> the inputs it reads, under xclim's variable names
PET_INPUTS = {"TW48": ("tas",), "HG85": ("tasmin", "tasmax"), "DA02": ("tasmin", "tasmax", "pr")}


def _required(positions: Mapping[str, Any], key: str) -> Any:
    if key not in positions:
        raise contract.ContractError(f"r_spei: the request has no {key!r} position")
    return positions[key]


def _choice(value: Any, choices: Collection[str], key: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise contract.ContractError(f"r_spei: {key} {value!r} is not one of {sorted(choices)}")
    return value


def calibration_years(period: Any) -> tuple[int, int]:
    """The first and last year of a ``YYYY/YYYY`` calibration period."""
    years = re.fullmatch(r"(\d{4})/(\d{4})", period, re.ASCII) if isinstance(period, str) else None
    if years is None or years[1] > years[2]:
        raise contract.ContractError(f"r_spei: calibration_period must be 'YYYY/YYYY' in order, not {period!r}")
    return int(years[1]), int(years[2])


def check_inputs(index: str, times: Sequence[str], units: Mapping[str, Any], pet_method: str = "") -> None:
    """Require the inputs the index takes, consecutive monthly labels, and the units SPEI assumes."""
    needed = PET_INPUTS.get(pet_method) if index == "pet" else _INDEX_INPUTS.get(index)
    if needed is None:
        raise contract.ContractError(f"r_spei: index must be one of {sorted([*_INDEX_INPUTS, 'pet'])}, not {index!r}")
    if sorted(units) != sorted(needed):
        raise contract.ContractError(f"r_spei: {index} takes the inputs {needed}, not {sorted(units)}")
    contract.require_consecutive_months(times)
    if index == "spei":  # an empty or non-string unit is not a unit, whatever the other series declares
        declared = units["precip"]
        if not isinstance(declared, str) or not declared.strip() or declared != units["pet"]:
            raise contract.ContractError(_UNIT_FREE_NOTE.format(units=dict(units)))
    if index == "pet":  # SPEI converts nothing: temperatures are read as degC and Pre as mm per month
        for name, unit in units.items():
            allowed = ("mm", "mm/month") if name == "pr" else ("degC",)
            if unit not in allowed:
                raise contract.ContractError(f"r_spei: input {name!r} must declare units in {allowed}, not {unit!r}")


def applied_period(times: Sequence[str]) -> str:
    """``YYYY/YYYY`` for a span of whole years, ``YYYY-MM/YYYY-MM`` when it does not start in January and end in December."""
    start, end = times[0], times[-1]
    if start[5:7] == "01" and end[5:7] == "12":
        return f"{start[:4]}/{end[:4]}"
    return f"{start[:7]}/{end[:7]}"


def standardized_call(
    index: str, positions: Mapping[str, Any], times: Sequence[str]
) -> tuple[dict[str, str], dict[str, Any]]:
    """Return the ``key=value`` arguments of compute.R and the effective method they amount to.

    ``times`` decide the span the calibration period covers: SPEI fits the months of the period that the
    data hold, so the effective method reports that span, not the requested one.
    """
    scale = _required(positions, "scale")
    if type(scale) is not int or scale < 1:
        raise contract.ContractError(f"r_spei: scale must be a positive integer, not {scale!r}")
    first_year, last_year = calibration_years(_required(positions, "calibration_period"))
    inside = [label for label in times if first_year <= int(label[:4]) <= last_year]
    if not inside:
        raise contract.ContractError(
            f"r_spei: calibration_period {first_year}/{last_year} shares no month with the data {times[0]} to {times[-1]}"
        )
    distribution = _choice(_required(positions, "distribution"), _DISTRIBUTIONS, "distribution")
    estimator = _choice(_required(positions, "estimator"), _ESTIMATORS, "estimator")
    if estimator == "ml" and distribution != "log_logistic":
        raise contract.ContractError(f"r_spei: ml fits log_logistic only, not {distribution!r}")
    arguments = {
        "scale": str(scale),
        "distribution": _DISTRIBUTIONS[distribution],
        "fit": _ESTIMATORS[estimator],
        "ref_start": str(first_year),
        "ref_end": str(last_year),
    }
    effective = {
        "accumulation": "sum",
        "scale": scale,
        "calendar_grouping": "calendar_month",
        "calibration_period": applied_period(inside),
        "distribution": distribution,
        "estimator": estimator,
        "location_offset": "fixed_0" if distribution == "gamma" else "fitted",
        "zero_handling": "none" if distribution == "log_logistic" else "zeros_excluded_from_fit_p0_not_applied",
        "plotting_position": "not_applicable",
        "inverse_normal": "exact",
        "output_bound": "none",
        "missing_data_minimum_sample": "nan_in_window_dropped_from_fit_needs_4",
        "fit_failure": "nan" if estimator == "ub_pwm" else "nan_every_value",
    }
    return arguments, effective


def pet_call(positions: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    """Return the compute.R arguments and the effective method of one PET request."""
    method = _choice(_required(positions, "pet_method"), PET_INPUTS, "pet_method")
    latitude = _required(positions, "latitude")
    if type(latitude) not in (int, float) or not -90 <= latitude <= 90:
        raise contract.ContractError(f"r_spei: latitude must be a number of degrees north, not {latitude!r}")
    effective: dict[str, Any] = {"pet_method": method, "latitude": latitude}
    if method == "TW48":  # the heat index comes from the monthly climatology of the whole series
        effective["calibration_period"] = "whole_record"
    return {"pet_method": method, "lat": repr(float(latitude))}, effective
