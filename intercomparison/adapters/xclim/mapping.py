"""Method positions to xclim 1.0.0 arguments (REFIMPL-12, issue 1614).

Standard library only, so the offline tests can import it without xclim. The rows follow the axis
ids of method_spec.schema.json; the readings of what xclim fixes are those of the `xclim` entries
of method-matrix.json (xclim 1.0.0, ``compute/_agro.py`` and ``compute/stats.py``).

One rule decides what happens to a requested position. If xclim takes the axis as an argument, the
token is turned into that argument, and a token with no xclim equivalent is an error. If xclim fixes
the axis, the effective method states what xclim does whatever was requested, and the driver's
``diff_method`` warns about the difference.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402


class Row(NamedTuple):
    status: str  # "argument": the position selects it; "fixed": xclim cannot honour another position
    xclim_argument: str
    note: str


# The table in README.md is these rows; a test keeps the two identical.
MAPPING: dict[str, Row] = {
    "accumulation": Row("fixed", "none", "rolling mean over `window`; a missing value propagates"),
    "scale": Row("argument", "window", "months"),
    "calendar_grouping": Row("fixed", "none", "calendar month, because the adapter passes freq='MS'"),
    "calibration_period": Row(
        "argument", "cal_start, cal_end", "xclim slices silently; the window it applied is reported"
    ),
    "distribution": Row("argument", "dist", "gamma, fisk, lognorm, genextreme"),
    "estimator": Row("argument", "method", "thom_closed_form (gamma APP), app, ml"),
    "location_offset": Row("argument", "fitkwargs floc", "fixed_0 passes floc=0, fitted passes nothing; no offset"),
    "zero_handling": Row(
        "argument", "prob_zero_interpolation, plotting_position_zero", "SPI only; SPEI is never zero-inflated"
    ),
    "plotting_position": Row("fixed", "none", "parametric fit; the zero position is under zero_handling"),
    "inverse_normal": Row("fixed", "none", "scipy norm ppf"),
    "output_bound": Row("fixed", "none", "clipped to +-8.21"),
    "missing_data_minimum_sample": Row(
        "fixed", "none", "NaN propagates through the window and is dropped from the fit; the fit needs 2 values"
    ),
    "fit_failure": Row("fixed", "none", "a NaN parameter makes the step NaN, silently"),
    "pet_method": Row("argument", "method", "BR65, HG85, TW48, MB05, FAO_PM98, DA02 or the long names"),
    "latitude": Row("argument", "lat", "degrees north"),
    "peta": Row("argument", "peta", "MB05 only"),
    "petb": Row("argument", "petb", "MB05 only"),
}

# xclim's fixed behaviour, as reported in the effective method of both indices.
_FIXED = {
    "accumulation": "mean",
    "calendar_grouping": "calendar_month",
    "plotting_position": "not_applicable",
    "inverse_normal": "exact",
    "output_bound": "clip_8.21",
    "missing_data_minimum_sample": "nan_propagates_in_window_fit_needs_2",
    "fit_failure": "nan",
}

# zero_handling token -> (prob_zero_interpolation, plotting_position_zero). xclim also takes a float
# and an (alpha, beta) pair; no study needs one, so neither has a token.
_ZERO_HANDLING = {
    "mass_n0_over_n": ("upper", "ecdf"),
    "mass_n0_over_n_plus_1": ("upper", "weibull"),
    "midrank_n0_over_n": ("center", "ecdf"),
    "midrank_n0_over_n_plus_1": ("center", "weibull"),
}

_DISTRIBUTIONS = ("gamma", "fisk", "lognorm", "genextreme")

# PET method name -> whether xclim 1.0.0 is only correct on daily input. On monthly input it raises
# nothing: BR65, HG85 and MB05 return zeros and FAO_PM98 a per-day value for the month.
_PET_METHODS = {
    **dict.fromkeys(("BR65", "baierrobertson65", "HG85", "hargreaves85"), True),
    **dict.fromkeys(("MB05", "mcguinnessbordne05", "FAO_PM98", "allen98"), True),
    **dict.fromkeys(("TW48", "thornthwaite48", "DA02", "droogersallen02"), False),
}
PET_INPUTS = ("tasmin", "tasmax", "tas", "hurs", "rsds", "rsus", "rlds", "rlus", "sfcWind", "pr")


def _required(positions: Mapping[str, Any], key: str) -> Any:
    if key not in positions:
        raise contract.ContractError(f"xclim: the request has no {key!r} position")
    return positions[key]


def _choice(value: Any, choices: Collection[str], key: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise contract.ContractError(f"xclim: {key} {value!r} is not one of {sorted(choices)}")
    return value


def standardized_call(index: str, positions: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the keyword arguments for SPI or SPEI and the effective method they amount to.

    The effective method has no ``calibration_period``: the caller reads the window xclim applied
    from the output's attributes.
    """
    scale = _required(positions, "scale")
    if type(scale) is not int or scale < 1:
        raise contract.ContractError(f"xclim: scale must be a positive integer, not {scale!r}")
    period = _required(positions, "calibration_period")
    years = re.fullmatch(r"(\d{4})/(\d{4})", period, re.ASCII) if isinstance(period, str) else None
    if years is None:
        raise contract.ContractError(f"xclim: calibration_period must be 'YYYY/YYYY', not {period!r}")
    distribution = _choice(_required(positions, "distribution"), _DISTRIBUTIONS, "distribution")
    estimator = _required(positions, "estimator")
    if estimator == "pwm":
        raise contract.ContractError("xclim: PWM needs an lmoments3 distribution, which the pinned environment lacks")
    _choice(estimator, ("thom_closed_form", "app", "ml"), "estimator")

    # APP on gamma is Thom's closed form: one token per behaviour
    if (estimator == "thom_closed_form") != (distribution == "gamma" and estimator != "ml"):
        raise contract.ContractError(
            f"xclim: gamma APP is 'thom_closed_form' and only gamma has it, not {estimator!r} with {distribution!r}"
        )
    approximate = estimator != "ml"
    if approximate and distribution == "genextreme":
        raise contract.ContractError("xclim: genextreme is fitted by ML only")
    location = _choice(
        positions.get("location_offset", "fixed_0" if approximate else "fitted"),
        ("fixed_0", "fitted"),
        "location_offset",
    )
    if approximate and location != "fixed_0":
        raise contract.ContractError("xclim: APP requires the location fixed at 0")

    kwargs: dict[str, Any] = {
        "freq": "MS",
        "window": scale,
        "dist": distribution,
        "method": "APP" if approximate else "ML",
        "fitkwargs": {"floc": 0} if location == "fixed_0" else {},
        "cal_start": f"{years[1]}-01-01",
        "cal_end": f"{years[2]}-12-31",
    }
    zero_handling = "none"  # fixed for SPEI: zero_inflated=False
    if index == "spi":
        zero_handling = _choice(positions.get("zero_handling", "mass_n0_over_n"), _ZERO_HANDLING, "zero_handling")
        kwargs["prob_zero_interpolation"], kwargs["plotting_position_zero"] = _ZERO_HANDLING[zero_handling]
    effective = {
        **_FIXED,
        "scale": scale,
        "distribution": distribution,
        "estimator": estimator,
        "location_offset": location,
        "zero_handling": zero_handling,
    }
    return kwargs, effective


def pet_call(
    positions: Mapping[str, Any], inputs: Collection[str], *, daily: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the non-array keyword arguments for PET and the effective method.

    ``inputs`` are the request's input names, which are xclim's argument names. xclim itself reports
    a missing one, and ignores one the method does not use.
    """
    method = _choice(_required(positions, "pet_method"), _PET_METHODS, "pet_method")
    if _PET_METHODS[method] and not daily:
        raise contract.ContractError(f"xclim: {method} needs daily input; on monthly input its result is wrong")
    latitude = _required(positions, "latitude")
    if isinstance(latitude, bool) or not isinstance(latitude, int | float) or not -90 <= latitude <= 90:
        raise contract.ContractError(f"xclim: latitude must be a number from -90 to 90, not {latitude!r}")
    unknown = sorted(set(inputs) - set(PET_INPUTS))
    if unknown:
        raise contract.ContractError(f"xclim: PET inputs are named after xclim arguments; unknown: {unknown}")
    kwargs: dict[str, Any] = {"method": method}
    if method in ("MB05", "mcguinnessbordne05"):
        kwargs.update({key: positions[key] for key in ("peta", "petb") if key in positions})
    effective = {**{k: v for k, v in kwargs.items() if k != "method"}, "pet_method": method}
    effective["latitude"] = float(latitude)
    return kwargs, effective
