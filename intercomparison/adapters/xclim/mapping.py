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

import datetime
import math
import re
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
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
    "location_offset": Row(
        "argument", "fitkwargs floc", "fixed_0 passes floc=0; gamma, fisk and lognorm then fit only values above 0"
    ),
    "zero_handling": Row(
        "argument", "prob_zero_interpolation, plotting_position_zero", "SPI only; SPEI is never zero-inflated"
    ),
    "plotting_position": Row("fixed", "none", "parametric fit; the zero position is under zero_handling"),
    "inverse_normal": Row("fixed", "none", "scipy norm ppf"),
    "output_bound": Row("fixed", "none", "clipped to +-8.21"),
    "missing_data_minimum_sample": Row(
        "fixed", "none", "NaN propagates through the window; the fit needs 2 values, for SPI 2 nonzero values"
    ),
    "fit_failure": Row("fixed", "none", "a NaN parameter gives NaN, silently; SPI still scores zeros"),
    "pet_method": Row("argument", "method", "BR65, HG85, TW48, MB05, FAO_PM98, DA02 or the long names"),
    "latitude": Row("argument", "lat", "degrees north"),
    "peta": Row("argument", "peta", "MB05 only; xclim's default is reported when absent"),
    "petb": Row("argument", "petb", "MB05 only; xclim's default is reported when absent"),
}

# xclim's fixed behaviour, as reported in the effective method of both indices.
_FIXED = {
    "accumulation": "mean",
    "calendar_grouping": "calendar_month",
    "plotting_position": "not_applicable",
    "inverse_normal": "exact",
    "output_bound": "clip_8.21",
    "missing_data_minimum_sample": "nan_propagates_in_window_fit_needs_2",
}
# SPI scores a zero from the zero mass alone, so a failed fit leaves zeros finite (up to +8.21)
_FIT_FAILURE = {"spi": "nan_except_zeros_scored_from_zero_mass", "spei": "nan"}

# declared units under which SPI and SPEI values are plainly monthly totals
_DEPTH_UNITS = ("mm", "cm", "mm/month", "inch", "in", "kg m-2")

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
# nothing: HG85, BR65 and MB05 lose their radiation (HG85 and MB05 give 0, BR65 keeps its temperature
# terms) and FAO_PM98 gives one day's value for the month.
_PET_METHODS = {
    **dict.fromkeys(("BR65", "baierrobertson65", "HG85", "hargreaves85"), True),
    **dict.fromkeys(("MB05", "mcguinnessbordne05", "FAO_PM98", "allen98"), True),
    **dict.fromkeys(("TW48", "thornthwaite48", "DA02", "droogersallen02"), False),
}
PET_INPUTS = ("tasmin", "tasmax", "tas", "hurs", "rsds", "rsus", "rlds", "rlus", "sfcWind", "pr")
# the PET methods that read `pr`; xclim converts it to mm/month, a month being 30.4375 days
_PRECIP_METHODS = ("DA02", "droogersallen02")
# how the adapter's unit registry reads the declared unit of `pr` (adapter._precip_unit_kind)
PRECIP_UNIT_KINDS = ("per_month", "rate", "not_rate")
# xclim 1.0.0's McGuinness-Bordne defaults (calibrated for the UK, per its docstring)
_MB05_DEFAULTS = {"peta": 0.00516409319477, "petb": 0.0874972822289}


def _required(positions: Mapping[str, Any], key: str) -> Any:
    if key not in positions:
        raise contract.ContractError(f"xclim: the request has no {key!r} position")
    return positions[key]


def _choice(value: Any, choices: Collection[str], key: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise contract.ContractError(f"xclim: {key} {value!r} is not one of {sorted(choices)}")
    return value


def is_daily(times: Sequence[str]) -> bool:
    """Whether the labels are consecutive ``YYYY-MM-DD`` days; otherwise require consecutive ``YYYY-MM``."""
    if len(times[0]) != len("YYYY-MM-DD"):
        contract.require_consecutive_months(times)
        return False
    try:
        first = datetime.date.fromisoformat(times[0])
    except ValueError as error:
        raise contract.ContractError(f"times do not start with a date: {times[0]!r}") from error
    for i, label in enumerate(times):
        if label != (first + datetime.timedelta(days=i)).isoformat():
            raise contract.ContractError(f"times are not consecutive days of the standard calendar: {label!r}")
    return True


def check_shared_time_axis(series: Mapping[str, Sequence[str]]) -> Sequence[str]:
    """Require every input series to share one time axis, and return it."""
    first, *others = series.values()
    if any(times != first for times in others):
        raise contract.ContractError("the input series do not share one time axis")
    return first


def tw48_temperatures(inputs: Collection[str]) -> tuple[str, ...]:
    """The temperature inputs xclim's TW48 reads: ``tas`` if supplied, otherwise ``tasmin`` and ``tasmax``."""
    return ("tas",) if "tas" in inputs else ("tasmin", "tasmax")


def pet_temperature_missing(series: Mapping[str, tuple[Sequence[str], Sequence[float]]]) -> bool:
    """Whether a temperature xclim's TW48 reads holds a missing value; other inputs cannot change its result."""
    return any(
        not math.isfinite(value) for name in tw48_temperatures(series) if name in series for value in series[name][1]
    )


def check_pet_units(units: Mapping[str, Any]) -> None:
    """Require every PET input to declare a unit string."""
    for name, unit in units.items():
        if not isinstance(unit, str):
            raise contract.ContractError(f"pet: input {name!r} declares no units")


def check_standardized_inputs(index: str, times: Sequence[str], units: Mapping[str, Any]) -> None:
    """Require monthly SPI or SPEI inputs, with one declared unit for the two series of a water budget."""
    needed = ("precip",) if index == "spi" else ("precip", "pet")
    if sorted(units) != sorted(needed):
        raise contract.ContractError(f"{index} takes the inputs {needed}, not {sorted(units)}")
    if is_daily(times):
        raise contract.ContractError(f"{index}: the adapter takes monthly totals, not daily data")
    if index == "spei" and (units["precip"] is None or units["precip"] != units["pet"]):
        raise contract.ContractError(f"spei: precip and pet must declare the same units, not {units}")


def applied_period(start: str, end: str) -> str:
    """``YYYY/YYYY`` for the window xclim applied; to the month when it does not cover whole years."""
    if start[5:7] == "01" and end[5:7] == "12":
        return f"{start[:4]}/{end[:4]}"
    return f"{start[:7]}/{end[:7]}"


def calibration_steps(kwargs: Mapping[str, Any], times: Sequence[str]) -> list[int]:
    """The steps inside ``cal_start`` to ``cal_end``, the slice xclim fits; it must be enough for xclim to run."""
    first, last = kwargs["cal_start"][:7], kwargs["cal_end"][:7]
    calibration = [i for i, label in enumerate(times) if first <= label <= last]
    if len(calibration) < 3:  # xclim infers the frequency of the slice, which takes 3 steps
        raise contract.ContractError(
            f"xclim: calibration_period shares {len(calibration)} month(s) with the data, and 3 are needed"
        )
    return calibration


def _ml_unit_notes(kwargs: Mapping[str, Any]) -> list[str]:
    """Warnings for the ML fits whose result can depend on the input's unit."""
    if kwargs["method"] != "ML":
        return []
    if not kwargs["fitkwargs"]:
        return [
            "ML with a fitted location: the result depends on the numeric scale of the input, so on its unit; "
            "scipy does not report whether its optimizer converged"
        ]
    if kwargs["dist"] == "genextreme":
        return [
            "ML with genextreme and a fixed location: the fit's optimizer can land on a different optimum when the "
            "input is rescaled, so the index can depend on its unit"
        ]
    return []


def _rolling_means(values: Sequence[float], window: int) -> list[float]:
    """The rolling mean xclim takes: NaN until the window fills, and NaN propagates."""
    return [math.nan] * min(window - 1, len(values)) + [
        sum(values[i - window + 1 : i + 1]) / window for i in range(window - 1, len(values))
    ]


def _count_by_month(times: Sequence[str], steps: Sequence[int], counts: Callable[[int], bool]) -> dict[str, int]:
    """For every calendar month among ``steps``, how many of its steps ``counts`` accepts."""
    found: dict[str, int] = dict.fromkeys((times[i][5:7] for i in steps), 0)
    for i in steps:
        found[times[i][5:7]] += counts(i)
    return found


def _spi_unfitted_notes(times: Sequence[str], calibration: Sequence[int], means: Sequence[float]) -> list[str]:
    """Warnings for the calendar months SPI cannot fit."""
    usable = _count_by_month(times, calibration, lambda i: math.isfinite(means[i]) and means[i] != 0)
    finite = _count_by_month(times, calibration, lambda i: math.isfinite(means[i]))
    unfitted = sorted(month for month, count in usable.items() if count < 2)
    no_finite = [month for month in unfitted if finite[month] == 0]
    partial = [month for month in unfitted if finite[month] > 0]
    notes = []
    if no_finite:
        notes.append(
            f"no fit for calendar month(s) {', '.join(no_finite)} (no finite calibration value): every step is NaN"
        )
    if partial:
        notes.append(
            f"no fit for calendar month(s) {', '.join(partial)} (fewer than 2 nonzero calibration values): "
            "nonzero steps are NaN, but zeros are still scored from the zero mass"
        )
    return notes


def _check_ml_constant_months(
    index: str, kwargs: Mapping[str, Any], times: Sequence[str], calibration: Sequence[int], means: Sequence[float]
) -> None:
    """Reject an ML fit on a constant calendar month, which has no unique solution.

    xclim fits each calendar month separately, so a constant month is a bad fit by itself. SPI fits
    no zero, and a location fixed at 0 fits nothing at or below 0; those cases have their own checks.
    """
    monthly: dict[str, list[float]] = {}
    for i in calibration:
        value = means[i]
        if not math.isfinite(value) or (index == "spi" and value == 0):
            continue
        if index == "spei" and kwargs["fitkwargs"] and value <= 0:
            continue
        monthly.setdefault(times[i][5:7], []).append(value)
    constant = sorted(month for month, found in monthly.items() if len(found) > 1 and len(set(found)) < 2)
    if constant:
        noun = "water budget" if index == "spei" else "precipitation"
        raise contract.ContractError(
            f"xclim: the calibration {noun} for month(s) {', '.join(constant)} is constant; "
            "the ML fit has no unique solution"
        )


def _check_spei_fixed_location_ml(
    kwargs: Mapping[str, Any], finite: Mapping[str, int], positive: Mapping[str, int]
) -> None:
    """Reject the fixed-location ML fits that fail on a water budget of 0 or less."""
    if kwargs["method"] != "ML" or not kwargs["fitkwargs"]:
        return
    if kwargs["dist"] in ("gamma", "lognorm"):
        raise contract.ContractError(
            "xclim: gamma and lognorm ML with a fixed location cannot fit a water budget of 0 or less"
        )
    if kwargs["dist"] == "fisk":
        # a month with too few finite values has its own no-fit note, not this refusal
        no_positive = sorted(month for month, count in positive.items() if count == 0 and finite[month] >= 2)
        if no_positive:
            raise contract.ContractError(
                f"xclim: fisk ML with a fixed location cannot fit calendar month(s) "
                f"{', '.join(no_positive)}, none of which has a water budget above 0"
            )


def _spei_notes(
    kwargs: Mapping[str, Any], times: Sequence[str], calibration: Sequence[int], means: Sequence[float]
) -> list[str]:
    """Warnings for the months SPEI cannot fit and the water budgets a zero-located fit drops."""
    finite = _count_by_month(times, calibration, lambda i: math.isfinite(means[i]))
    positive = _count_by_month(times, calibration, lambda i: math.isfinite(means[i]) and means[i] > 0)
    notes = []
    unfitted = sorted(month for month, count in finite.items() if count < 2)
    if unfitted:
        notes.append(
            f"no fit for calendar month(s) {', '.join(unfitted)} (fewer than 2 finite calibration values): "
            "every step is NaN"
        )
    outside = sum(1 for value in means if value <= 0)
    if outside:
        _check_spei_fixed_location_ml(kwargs, finite, positive)
        if kwargs["fitkwargs"] and kwargs["dist"] != "genextreme":  # which drops no value
            notes.append(
                f"floc=0: xclim fits only water budgets above 0; {outside} step(s) in the record have a budget "
                "of 0 or less, and score -8.21 only in a calendar month that has a fit"
            )
    return notes


def standardized_notes(
    index: str, kwargs: Mapping[str, Any], times: Sequence[str], values: Sequence[float], units: Any
) -> list[str]:
    """Warnings for what xclim does silently with these data. ``values`` are SPEI's water budgets.

    For SPI they are the precipitation totals. Also rejects a calibration window that shares too
    few months with the data for xclim to run, and an ML fit that has no unique solution.
    """
    calibration = calibration_steps(kwargs, times)
    notes = []
    if units not in _DEPTH_UNITS:
        notes.append(f"declared units {units!r} are not a depth unit; the values are treated as monthly totals")
    notes += _ml_unit_notes(kwargs)
    means = _rolling_means(values, kwargs["window"])
    if index == "spi":
        notes += _spi_unfitted_notes(times, calibration, means)
    if kwargs["method"] == "ML":
        _check_ml_constant_months(index, kwargs, times, calibration, means)
    if index == "spei":
        notes += _spei_notes(kwargs, times, calibration, means)
    return notes


def pet_notes(method: str, times: Sequence[str], *, daily: bool, missing: bool = False) -> list[str]:
    """Warnings for partial periods, which TW48 and DA02 (the methods that resample) do not report.

    Also rejects a request that gives too few output steps for xclim to run.
    """
    # xclim infers the output frequency, which takes 3 steps; TW48 and DA02 give months
    steps = len({t[:7] for t in times}) if daily and not _PET_METHODS[method] else len(times)
    if steps < 3:
        raise contract.ContractError(f"xclim: {method} gives {steps} output step(s), and 3 are needed")
    if _PET_METHODS[method]:
        return []
    notes = []
    if daily:
        after = datetime.date.fromisoformat(times[-1]) + datetime.timedelta(days=1)
        if not (times[0].endswith("-01") and after.day == 1):
            notes.append(f"{method}: a partial month is averaged over its days and reported as a whole month")
    starts, ends = ("-01-01", "-12-31") if daily else ("-01", "-12")
    if method in ("TW48", "thornthwaite48") and not (times[0].endswith(starts) and times[-1].endswith(ends)):
        notes.append("TW48: xclim sums the heat index per calendar year, so a partial year gets a partial heat index")
    if missing and method in ("TW48", "thornthwaite48"):
        notes.append("TW48: a missing value in a calendar year changes the heat index for every step of that year")
    return notes


def _calibration_years(period: Any) -> tuple[str, str]:
    """The first and last year of a ``YYYY/YYYY`` calibration period."""
    years = re.fullmatch(r"(\d{4})/(\d{4})", period, re.ASCII) if isinstance(period, str) else None
    if years is None or years[1] > years[2]:
        raise contract.ContractError(f"xclim: calibration_period must be 'YYYY/YYYY' in order, not {period!r}")
    return years[1], years[2]


def reads_precip(method: str) -> bool:
    """Whether the PET method reads `pr`; every other method ignores it, whatever its unit."""
    return method in _PRECIP_METHODS


def pet_precip_notes(method: str, kind: str | None, units: Any) -> list[str]:
    """Warn about, or reject, the declared unit of `pr` for a method that reads it.

    ``kind`` is how the adapter's unit registry reads ``units``: one of ``PRECIP_UNIT_KINDS``, or
    None when the request has no `pr`. The adapter keeps the declared unit, so the warning records
    what xclim 1.0.0 does with it rather than changing the value. xclim's DA02 converts `pr` to
    mm/month with a fixed month of 30.4375 days; only a unit per month passes through unscaled.
    """
    if not reads_precip(method) or kind is None:
        return []
    _choice(kind, PRECIP_UNIT_KINDS, "pr unit kind")
    if kind == "not_rate":
        raise contract.ContractError(
            f"xclim: {method} takes pr as a rate, such as mm/month or mm/d, not {units!r}; "
            "a monthly total is declared mm/month"
        )
    if kind == "rate":
        return [
            f"{method}: xclim converts pr from {units!r} to mm/month with a month of 30.4375 days, "
            "not the length of each month"
        ]
    return []


def standardized_call(index: str, positions: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the keyword arguments for SPI or SPEI and the effective method they amount to.

    The effective method has no ``calibration_period``: the caller reads the window xclim applied
    from the output's attributes.
    """
    scale = _required(positions, "scale")
    if type(scale) is not int or scale < 1:
        raise contract.ContractError(f"xclim: scale must be a positive integer, not {scale!r}")
    first_year, last_year = _calibration_years(_required(positions, "calibration_period"))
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
        "cal_start": f"{first_year}-01-01",
        "cal_end": f"{last_year}-12-31",
    }
    zero_handling = "none"  # fixed for SPEI: zero_inflated=False
    if index == "spi":
        zero_handling = _choice(positions.get("zero_handling", "mass_n0_over_n"), _ZERO_HANDLING, "zero_handling")
        kwargs["prob_zero_interpolation"], kwargs["plotting_position_zero"] = _ZERO_HANDLING[zero_handling]
    effective = {
        **_FIXED,
        "fit_failure": _FIT_FAILURE[index],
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
        for key, default in _MB05_DEFAULTS.items():
            value = positions.get(key, default)
            if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
                raise contract.ContractError(f"xclim: {key} must be a finite number, not {value!r}")
            kwargs[key] = value
    # reported as requested, type included: diff_method treats 40 and 40.0 as different
    effective = {**{k: v for k, v in kwargs.items() if k != "method"}, "pet_method": method, "latitude": latitude}
    return kwargs, effective
