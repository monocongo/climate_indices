"""The xclim comparator adapter (REFIMPL-12, issue 1614).

xclim lives in the adapter's own locked environment, which CI does not build. CI checks the
position-to-argument mapping and the frozen outputs of the pinned adapter against references that
do not use xclim. The live rerun runs only where that environment already exists.
"""

from __future__ import annotations

import calendar
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from scipy import stats

import climate_indices
from climate_indices.compute import Periodicity
from climate_indices.vocabulary import Distribution

ROOT = Path(__file__).parent.parent
ADAPTER_DIR = ROOT / "intercomparison" / "adapters" / "xclim"
FIXTURES = ADAPTER_DIR / "fixtures"
sys.path.insert(0, str(ROOT / "intercomparison"))
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mapping = _load("xclim_adapter_mapping", ADAPTER_DIR / "mapping.py")

CASES = tuple(sorted(path.name for path in FIXTURES.iterdir() if path.is_dir()))

THOM_POSITIONS = {
    "accumulation": "sum",
    "scale": 3,
    "distribution": "gamma",
    "estimator": "thom_closed_form",
    "zero_handling": "mass_n0_over_n",
    "calendar_grouping": "calendar_month",
    "calibration_period": "2001/2010",
}


def _inputs(case: str) -> dict[str, tuple[list[str], np.ndarray]]:
    request = contract.read_request(FIXTURES / case / "request.json")
    series = {}
    for name, entry in request["inputs"].items():
        times, values = contract.read_entry_series(FIXTURES / case, entry, name)
        series[name] = (times, np.asarray(values))
    return series


# how xclim's unit registry reads each `pr` unit the fixtures declare (adapter._precip_unit_kind);
# the live rerun checks the adapter's own reading against the frozen warnings
PR_UNIT_KINDS = {"mm/d": "rate"}


def _expected(case: str) -> tuple[dict[str, Any], list[str], np.ndarray]:
    """The frozen result of one case, with its output hash verified."""
    directory = FIXTURES / case / "expected"
    result = contract.read_result(directory / "result.json")
    ((name, entry),) = result["outputs"].items()
    times, values = contract.read_entry_series(directory, entry, name)
    return result, times, np.asarray(values)


# --- position-to-argument mapping ---


def test_mapping_has_a_row_for_every_method_axis() -> None:
    schema = json.loads((ROOT / "docs/research/reference-papers/method_spec.schema.json").read_text())
    assert set(schema["$defs"]["axis_id"]["enum"]) <= set(mapping.MAPPING)
    assert {row.status for row in mapping.MAPPING.values()} == {"argument", "fixed"}


def test_readme_table_matches_the_mapping() -> None:
    readme = (ADAPTER_DIR / "README.md").read_text(encoding="utf-8")
    table = readme.split("| Position | Status | xclim argument | Note |")[1].split("\n\n")[0]
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in table.splitlines() if line.startswith("| `")]
    assert {row[0].strip("`"): row[1:] for row in cells} == {axis: list(row) for axis, row in mapping.MAPPING.items()}


def test_aligned_thom_positions_become_app_with_the_location_fixed_at_zero() -> None:
    kwargs, effective = mapping.standardized_call("spi", THOM_POSITIONS)
    assert kwargs == {
        "freq": "MS",
        "window": 3,
        "dist": "gamma",
        "method": "APP",
        "fitkwargs": {"floc": 0},
        "cal_start": "2001-01-01",
        "cal_end": "2010-12-31",
        "prob_zero_interpolation": "upper",
        "plotting_position_zero": "ecdf",
    }
    # accumulation is fixed inside xclim: the true value is reported so that the driver warns
    assert effective["accumulation"] == "mean"
    assert effective["estimator"] == "thom_closed_form"
    assert effective["location_offset"] == "fixed_0"
    assert "calibration_period" not in effective  # the adapter reads the applied window from xclim


@pytest.mark.parametrize(
    ("token", "interpolation", "plotting"),
    [
        ("mass_n0_over_n", "upper", "ecdf"),
        ("mass_n0_over_n_plus_1", "upper", "weibull"),
        ("midrank_n0_over_n", "center", "ecdf"),
        ("midrank_n0_over_n_plus_1", "center", "weibull"),
    ],
)
def test_zero_handling_tokens(token: str, interpolation: str, plotting: str) -> None:
    kwargs, effective = mapping.standardized_call("spi", {**THOM_POSITIONS, "zero_handling": token})
    assert (kwargs["prob_zero_interpolation"], kwargs["plotting_position_zero"]) == (interpolation, plotting)
    assert effective["zero_handling"] == token


def test_ml_leaves_the_location_free_unless_it_is_fixed() -> None:
    positions = {**THOM_POSITIONS, "distribution": "fisk", "estimator": "ml"}
    kwargs, effective = mapping.standardized_call("spi", positions)
    assert (kwargs["method"], kwargs["fitkwargs"], effective["location_offset"]) == ("ML", {}, "fitted")
    kwargs, effective = mapping.standardized_call("spi", {**positions, "location_offset": "fixed_0"})
    assert (kwargs["fitkwargs"], effective["location_offset"]) == ({"floc": 0}, "fixed_0")


def test_a_failed_spi_fit_is_not_reported_as_a_missing_step() -> None:
    _, spi = mapping.standardized_call("spi", THOM_POSITIONS)
    _, spei = mapping.standardized_call("spei", THOM_POSITIONS)
    assert (spi["fit_failure"], spei["fit_failure"]) == ("nan_except_zeros_scored_from_zero_mass", "nan")


def test_spei_has_no_zero_handling() -> None:
    kwargs, effective = mapping.standardized_call("spei", {**THOM_POSITIONS, "distribution": "fisk", "estimator": "ml"})
    assert "prob_zero_interpolation" not in kwargs
    assert "plotting_position_zero" not in kwargs
    # the SPI token was requested, SPEI cannot honour it, and the driver's diff will say so
    assert effective["zero_handling"] == "none"


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"estimator": "pwm"}, "lmoments3"),
        ({"estimator": "unbiased"}, "estimator"),
        ({"distribution": "pearson3"}, "distribution"),
        ({"location_offset": "fitted"}, "location"),
        ({"location_offset": "shifted"}, "location_offset"),
        ({"estimator": "app"}, "thom_closed_form"),
        ({"distribution": "fisk"}, "thom_closed_form"),
        ({"distribution": "genextreme", "estimator": "app", "location_offset": "fixed_0"}, "genextreme"),
        ({"distribution": "fisk", "estimator": "app"}, "location"),
        ({"zero_handling": "center_of_mass"}, "zero_handling"),
        ({"scale": 3.0}, "scale"),
        ({"scale": True}, "scale"),
        ({"scale": 0}, "scale"),
        ({"calibration_period": "2001-01/2010-12"}, "calibration_period"),
        ({"calibration_period": "2010/2001"}, "calibration_period"),
    ],
)
def test_positions_xclim_cannot_realize_are_rejected(change: dict[str, Any], match: str) -> None:
    positions = {**THOM_POSITIONS, **change}
    if change == {"distribution": "fisk", "estimator": "app"}:
        positions["location_offset"] = "fitted"
    with pytest.raises(contract.ContractError, match=match):
        mapping.standardized_call("spi", positions)


@pytest.mark.parametrize("key", ["scale", "distribution", "estimator", "calibration_period"])
def test_a_missing_required_position_is_rejected(key: str) -> None:
    positions = {k: v for k, v in THOM_POSITIONS.items() if k != key}
    with pytest.raises(contract.ContractError, match=key):
        mapping.standardized_call("spi", positions)


@pytest.mark.parametrize(
    "method",
    ["BR65", "HG85", "MB05", "FAO_PM98", "baierrobertson65", "hargreaves85", "mcguinnessbordne05", "allen98"],
)
def test_daily_only_pet_methods_refuse_monthly_input(method: str) -> None:
    # xclim 1.0.0 raises nothing: BR65, HG85 and MB05 lose their radiation, FAO_PM98 gives one day for the month
    with pytest.raises(contract.ContractError, match="daily"):
        mapping.pet_call({"pet_method": method, "latitude": 40.0}, ["tasmin", "tasmax"], daily=False)


@pytest.mark.parametrize("method", ["TW48", "thornthwaite48", "DA02"])
def test_pet_methods_that_resample_take_monthly_input(method: str) -> None:
    kwargs, effective = mapping.pet_call({"pet_method": method, "latitude": 40}, ["tas"], daily=False)
    assert kwargs == {"method": method}
    requested = {"pet_method": method, "latitude": 40}
    assert effective == requested
    assert contract.diff_method(requested, effective) == []  # an integer latitude stays an integer


@pytest.mark.parametrize("method", ["mcguinnessbordne05", "droogersallen02"])
def test_long_pet_aliases_are_accepted(method: str) -> None:
    kwargs, effective = mapping.pet_call({"pet_method": method, "latitude": 40.0}, ["tas"], daily=True)
    assert effective["pet_method"] == method


def test_mcguinness_bordne_coefficients_are_passed_and_reported() -> None:
    positions = {"pet_method": "MB05", "latitude": 40.0, "peta": 0.0147, "petb": 0.07353}
    kwargs, effective = mapping.pet_call(positions, ["tas"], daily=True)
    assert kwargs == {"method": "MB05", "peta": 0.0147, "petb": 0.07353}
    assert effective["peta"] == 0.0147
    # absent coefficients are xclim's own defaults, and the effective method must name them
    kwargs, effective = mapping.pet_call({"pet_method": "MB05", "latitude": 40.0}, ["tas"], daily=True)
    assert (kwargs["peta"], kwargs["petb"]) == (0.00516409319477, 0.0874972822289)
    assert (effective["peta"], effective["petb"]) == (kwargs["peta"], kwargs["petb"])
    # xclim ignores them for every other method, so they are neither passed nor reported there
    kwargs, effective = mapping.pet_call({**positions, "pet_method": "HG85"}, ["tasmin", "tasmax"], daily=True)
    assert kwargs == {"method": "HG85"}
    assert "peta" not in effective


@pytest.mark.parametrize("method", ["DA02", "droogersallen02"])
def test_da02_pr_as_a_rate_not_per_month_is_noted(method: str) -> None:
    """xclim converts DA02's pr to mm/month with a 30.4375-day month; the adapter keeps the unit and says so."""
    (note,) = mapping.pet_precip_notes(method, "rate", "mm/d")
    assert "'mm/d'" in note
    assert "30.4375 days" in note
    assert mapping.pet_precip_notes(method, "per_month", "mm/month") == []
    assert mapping.pet_precip_notes(method, None, None) == []  # xclim reports a missing pr itself


def test_da02_pr_that_is_not_a_rate_is_refused() -> None:
    # xclim 1.0.0 raises its own ValidationError here; the adapter refuses with the reason instead
    with pytest.raises(contract.ContractError, match="takes pr as a rate"):
        mapping.pet_precip_notes("DA02", "not_rate", "mm")


@pytest.mark.parametrize("method", ["TW48", "HG85", "MB05"])
def test_methods_that_ignore_pr_do_not_check_its_unit(method: str) -> None:
    assert not mapping.reads_precip(method)
    assert mapping.pet_precip_notes(method, "not_rate", "mm") == []


def test_an_unknown_pr_unit_kind_is_rejected() -> None:
    with pytest.raises(contract.ContractError, match="pr unit kind"):
        mapping.pet_precip_notes("DA02", "depth", "mm")


@pytest.mark.parametrize(
    ("positions", "inputs", "match"),
    [
        ({"pet_method": "PM56", "latitude": 40.0}, ["tas"], "pet_method"),
        ({"pet_method": "TW48"}, ["tas"], "latitude"),
        ({"pet_method": "TW48", "latitude": 91.0}, ["tas"], "latitude"),
        ({"pet_method": "TW48", "latitude": math.nan}, ["tas"], "latitude"),
        ({"pet_method": "TW48", "latitude": True}, ["tas"], "latitude"),
        ({"pet_method": "MB05", "latitude": 40.0, "peta": True}, ["tas"], "peta"),
        ({"pet_method": "MB05", "latitude": 40.0, "petb": math.nan}, ["tas"], "petb"),
        ({"pet_method": "MB05", "latitude": 40.0, "petb": "0.07"}, ["tas"], "petb"),
        ({"pet_method": "TW48", "latitude": 40.0}, ["temperature"], "temperature"),
    ],
)
def test_bad_pet_requests_are_rejected(positions: dict[str, Any], inputs: list[str], match: str) -> None:
    with pytest.raises(contract.ContractError, match=match):
        mapping.pet_call(positions, inputs, daily=True)


# --- the adapter's data checks (standard library, so they run without xclim) ---


def _days(first: str, last: str) -> list[str]:
    return [str(day) for day in np.arange(first, np.datetime64(last) + 1, dtype="datetime64[D]")]


def _months(first_year: int, years: int) -> list[str]:
    return [f"{y}-{m:02d}" for y in range(first_year, first_year + years) for m in range(1, 13)]


def test_time_labels_are_daily_or_consecutive_months() -> None:
    assert mapping.is_daily(["2004-02-28", "2004-02-29", "2004-03-01"])
    assert not mapping.is_daily(["2004-12", "2005-01"])
    for bad in (["2004-02-28", "2004-03-01"], ["2003-02-29"], ["2004-01", "2004-03"]):
        with pytest.raises(contract.ContractError, match="times"):
            mapping.is_daily(bad)


@pytest.mark.parametrize(
    ("index", "units", "times", "match"),
    [
        ("spei", {"precip": "mm", "pet": "inch"}, ["2001-01"], "same units"),
        ("spei", {"precip": None, "pet": None}, ["2001-01"], "same units"),
        ("spei", {"precip": "mm"}, ["2001-01"], "inputs"),
        ("spi", {"precip": "mm", "pet": "mm"}, ["2001-01"], "inputs"),
        ("spi", {"precip": "mm"}, ["2001-01-01"], "daily"),
    ],
)
def test_bad_standardized_inputs_are_rejected(index: str, units: dict[str, Any], times: list[str], match: str) -> None:
    with pytest.raises(contract.ContractError, match=match):
        mapping.check_standardized_inputs(index, times, units)


@pytest.mark.parametrize(
    ("start", "end", "period"),
    [
        ("2001-01-01", "2010-12-01", "2001/2010"),
        ("2001-07-01", "2010-12-01", "2001-07/2010-12"),
        ("2001-01-01", "2010-06-01", "2001-01/2010-06"),
    ],
)
def test_a_window_cut_inside_a_year_is_reported_to_the_month(start: str, end: str, period: str) -> None:
    assert mapping.applied_period(start, end) == period


def _notes(index: str, values: list[float], units: str = "mm", **positions: Any) -> list[str]:
    kwargs, _ = mapping.standardized_call(
        index, {**THOM_POSITIONS, "scale": 1, "calibration_period": "2001/2003", **positions}
    )
    return mapping.standardized_notes(index, kwargs, _months(2001, 3), values, units)


def test_ordinary_data_raise_no_note() -> None:
    assert _notes("spi", [1.0 + i for i in range(36)]) == []


def test_a_note_at_the_fixture_scale() -> None:
    kwargs, _ = mapping.standardized_call("spi", {**THOM_POSITIONS, "calibration_period": "2001/2003"})
    notes = mapping.standardized_notes("spi", kwargs, _months(2001, 3), [0.0] * 36, "mm")
    assert any("calendar month" in note for note in notes)


def test_spi_months_without_two_nonzero_values_are_named() -> None:
    values = [1.0 + i for i in range(36)]
    values[6] = values[18] = 0.0  # two of the three Julys
    (note,) = _notes("spi", values)
    assert "calendar month(s) 07" in note


def test_a_window_far_longer_than_the_record_is_noted_without_padding_to_its_length() -> None:
    (note,) = _notes("spi", [1.0] * 36, scale=10**12)  # padding to the window would exhaust memory
    assert note.startswith("no fit for calendar month(s)")


def test_spei_budgets_outside_a_zero_located_fit_are_counted() -> None:
    values = [5.0 + i for i in range(36)]  # varying, so no calendar month is constant
    values[3], values[4] = -2.0, 0.0
    (note,) = _notes("spei", values, distribution="fisk", estimator="app", location_offset="fixed_0")
    assert "2 step(s)" in note
    # genextreme drops no value from its fit: no -8.21 budget note, but its ML fit is unit-dependent
    (note,) = _notes("spei", values, distribution="genextreme", estimator="ml", location_offset="fixed_0")
    assert "genextreme" in note
    assert "optimizer" in note
    (note,) = _notes("spei", values, distribution="fisk", estimator="ml", location_offset="fitted")
    assert "unit" in note  # a fitted location keeps the negative budgets, but depends on the unit


def test_a_budget_below_zero_outside_the_calibration_window_is_counted() -> None:
    """xclim applies the calibration fit to every step, so the count covers the whole record."""
    values = [5.0 + i for i in range(36)]
    values[30] = -3.0  # 2003-07, outside a 2001/2002 calibration window
    (note,) = _notes(
        "spei", values, distribution="fisk", estimator="app", location_offset="fixed_0", calibration_period="2001/2002"
    )
    assert "1 step(s)" in note


def test_a_rate_unit_is_noted() -> None:
    (note,) = _notes("spi", [1.0 + i for i in range(36)], units="mm/d")
    assert "not a depth unit" in note


def test_centimetres_and_kg_m2_are_depth_units() -> None:
    for units in ("cm", "kg m-2"):
        assert _notes("spi", [1.0 + i for i in range(36)], units=units) == []


def test_spi_all_nan_month_is_noted_as_no_finite_value() -> None:
    values = [1.0 + i for i in range(36)]
    values[0] = values[12] = values[24] = math.nan  # all three Januaries
    (note,) = _notes("spi", values)
    assert "calendar month(s) 01" in note
    assert "no finite calibration value" in note


def test_spei_months_without_two_finite_values_are_named() -> None:
    values = [5.0 + i for i in range(36)]
    values[0] = values[12] = math.nan  # two of the three Januaries
    notes = _notes("spei", values, distribution="fisk", estimator="ml")
    (note,) = [text for text in notes if "calendar month(s)" in text]
    assert "calendar month(s) 01" in note
    assert "fewer than 2 finite" in note


def test_spei_gamma_ml_with_a_fixed_location_and_a_nonpositive_budget_is_refused() -> None:
    values = [5.0 + i for i in range(36)]
    values[3] = -2.0
    with pytest.raises(contract.ContractError, match="cannot fit"):
        _notes("spei", values, distribution="gamma", estimator="ml", location_offset="fixed_0")


def test_spei_ml_with_a_constant_budget_is_refused() -> None:
    with pytest.raises(contract.ContractError, match="constant"):
        _notes("spei", [5.0] * 36, distribution="fisk", estimator="ml")


def test_spei_ml_with_one_constant_calendar_month_is_refused() -> None:
    """xclim fits each calendar month separately, so a varying record hides a constant month."""
    values = [5.0 + i for i in range(36)]
    values[0] = values[12] = values[24] = 7.0  # January alone is constant
    with pytest.raises(contract.ContractError, match="constant") as error:
        _notes("spei", values, distribution="fisk", estimator="ml")
    assert "month(s) 01" in str(error.value)


def test_spi_ml_with_one_constant_calendar_month_is_refused() -> None:
    """SPI is fitted per calendar month too, so its ML fit has no unique solution for a constant month."""
    values = [5.0 + i for i in range(36)]
    values[0] = values[12] = values[24] = 9.0  # January alone is constant
    with pytest.raises(contract.ContractError, match="precipitation for month\\(s\\) 01") as error:
        _notes("spi", values, estimator="ml", location_offset="fixed_0")
    assert "constant" in str(error.value)


def test_spi_ml_leaves_a_zero_out_of_its_constant_month_check() -> None:
    """xclim fits no zero for SPI, so two equal values and a zero leave January with no unique fit."""
    values = [5.0 + i for i in range(36)]
    values[0], values[12], values[24] = 7.0, 7.0, 0.0
    with pytest.raises(contract.ContractError, match="constant"):
        _notes("spi", values, estimator="ml", location_offset="fixed_0")


def test_spei_fisk_ml_with_a_fixed_location_and_a_month_below_zero_is_refused() -> None:
    """xclim drops every value at or below 0 from a fixed-location fit, so a dry month cannot fit."""
    values = [5.0 + i for i in range(36)]
    values[0] = values[12] = values[24] = 0.0  # January never has a budget above 0
    with pytest.raises(contract.ContractError, match="none of which has a water budget above 0"):
        _notes("spei", values, distribution="fisk", estimator="ml", location_offset="fixed_0")


def test_a_nonpositive_constant_month_reports_the_fixed_location_reason() -> None:
    """A month fixed at 0 with no positive value is a fit failure, not a constant sample."""
    values = [5.0 + i for i in range(36)]
    values[0] = values[12] = values[24] = 0.0
    with pytest.raises(contract.ContractError, match="cannot fit a water budget of 0 or less"):
        _notes("spei", values, distribution="gamma", estimator="ml", location_offset="fixed_0")


def test_tw48_missing_value_is_noted() -> None:
    (note,) = mapping.pet_notes("TW48", _months(2001, 3), daily=False, missing=True)
    assert "missing value" in note


def test_tw48_scans_only_the_temperatures_it_fits() -> None:
    """xclim's TW48 reads `tas`, or `tasmin` and `tasmax`; a NaN in `pr` changes no heat index."""
    assert mapping.tw48_temperatures({"tas": None, "pr": None}) == ("tas",)
    assert mapping.tw48_temperatures({"tasmin": None, "tasmax": None, "pr": None}) == ("tasmin", "tasmax")
    # a temperature the request omits is not scanned: the scan must not index a series that is absent
    assert mapping.pet_temperature_missing({"tasmax": (["2001-01"], [20.0])}) is False
    assert mapping.pet_temperature_missing({"tasmax": (["2001-01"], [math.nan])}) is True
    assert mapping.pet_temperature_missing({"tas": (["2001-01"], [20.0]), "pr": (["2001-01"], [math.nan])}) is False


def test_shared_time_axis_is_checked() -> None:
    mapping.check_shared_time_axis({"a": ["2001-01"], "b": ["2001-01"]})
    with pytest.raises(contract.ContractError, match="share one time axis"):
        mapping.check_shared_time_axis({"a": ["2001-01"], "b": ["2001-02"]})


def test_pet_units_are_required() -> None:
    mapping.check_pet_units({"tas": "degC"})
    with pytest.raises(contract.ContractError, match="declares no units"):
        mapping.check_pet_units({"tas": None})


def test_a_calibration_window_outside_the_data_is_a_contract_error() -> None:
    with pytest.raises(contract.ContractError, match="calibration_period shares 0"):
        _notes("spi", [1.0] * 36, calibration_period="1981/2000")


@pytest.mark.parametrize("times", [["2001-12"], ["2001-11", "2001-12"]])
def test_a_calibration_window_sharing_one_or_two_months_is_rejected(times: list[str]) -> None:
    kwargs, _ = mapping.standardized_call("spi", {**THOM_POSITIONS, "calibration_period": "2001/2001"})
    with pytest.raises(contract.ContractError, match="shares"):
        mapping.standardized_notes("spi", kwargs, times, [1.0] * len(times), "mm")


@pytest.mark.parametrize(
    ("method", "times", "daily", "expected"),
    [
        ("TW48", _months(2001, 2), False, []),
        ("TW48", _months(2001, 2)[:-1], False, ["heat index"]),
        ("TW48", _days("2001-01-01", "2001-03-15"), True, ["partial month", "heat index"]),
        ("DA02", _days("2001-01-31", "2001-03-01"), True, ["partial month"]),
        ("DA02", _months(2001, 1)[2:5], False, []),
        ("HG85", _days("2001-01-31", "2001-02-02"), True, []),
    ],
)
def test_partial_periods_are_noted_for_the_pet_methods_that_resample(
    method: str, times: list[str], daily: bool, expected: list[str]
) -> None:
    notes = mapping.pet_notes(method, times, daily=daily)
    assert len(notes) == len(expected)
    for note, text in zip(notes, expected, strict=True):
        assert text in note


@pytest.mark.parametrize(
    ("method", "times", "daily"),
    [
        ("TW48", _days("2001-01-01", "2001-01-31"), True),
        ("DA02", _days("2001-01-31", "2001-02-01"), True),
        ("HG85", _days("2001-01-31", "2001-02-01"), True),
        ("TW48", ["2001-01", "2001-02"], False),
    ],
)
def test_pet_requests_with_fewer_than_three_output_steps_are_rejected(
    method: str, times: list[str], daily: bool
) -> None:
    with pytest.raises(contract.ContractError, match="3 are needed"):
        mapping.pet_notes(method, times, daily=daily)


# --- frozen outputs of the pinned adapter, against references that do not use xclim ---


@pytest.mark.parametrize("case", CASES)
def test_frozen_result_is_intact_and_from_the_pinned_version(case: str) -> None:
    result, times, values = _expected(case)
    assert (result["comparator"], result["version"]) == ("xclim", "1.0.0")
    assert len(times) == len(values)
    assert np.isfinite(values).sum() >= len(values) - 2  # only the window start may be missing
    # a regenerated fixture with shifted labels would otherwise pass every other frozen-output test
    assert times == next(iter(_inputs(case).values()))[0]


STANDARDIZED_CASES = tuple(case for case in CASES if not case.startswith("pet_"))
# what the driver records beyond the accumulation, which xclim always rolls as a mean
APPLIED_OTHERWISE = {
    "spi_gamma_app_midyear": ["position 'calibration_period': requested '2001/2011', applied '2001-07/2011-06'"],
}


@pytest.mark.parametrize("case", STANDARDIZED_CASES)
def test_frozen_effective_method_applies_what_was_requested(case: str) -> None:
    requested = contract.read_request(FIXTURES / case / "request.json")["positions"]
    result, _, _ = _expected(case)
    # xclim rolls a mean; every other requested position is applied as requested, unless the record
    # cuts the calibration years short
    assert contract.diff_method(requested, result["effective_method"]) == [
        "position 'accumulation': requested 'sum', applied 'mean'",
        *APPLIED_OTHERWISE.get(case, []),
    ]


@pytest.mark.parametrize("case", CASES)
def test_frozen_metadata_is_what_the_mapping_says(case: str) -> None:
    request = contract.read_request(FIXTURES / case / "request.json")
    positions, inputs = request["positions"], _inputs(case)
    times = next(iter(inputs.values()))[0]
    result, _, _ = _expected(case)
    if request["index"] == "pet":
        daily = mapping.is_daily(times)
        kwargs, effective = mapping.pet_call(positions, list(inputs), daily=daily)
        notes = mapping.pet_notes(effective["pet_method"], times, daily=daily)
        pr_unit = request["inputs"]["pr"]["units"] if "pr" in inputs else None
        kind = PR_UNIT_KINDS[pr_unit] if pr_unit is not None and mapping.reads_precip(kwargs["method"]) else None
        notes += mapping.pet_precip_notes(kwargs["method"], kind, pr_unit)
    else:
        mapping.check_standardized_inputs(
            request["index"], times, {name: request["inputs"][name]["units"] for name in inputs}
        )
        kwargs, effective = mapping.standardized_call(request["index"], positions)
        # The adapter reads the window from xclim's output; derive it from the record instead: the
        # first and last month the record shares with the requested years.
        steps = mapping.calibration_steps(kwargs, times)
        effective["calibration_period"] = mapping.applied_period(times[steps[0]], times[steps[-1]])
        values = inputs["precip"][1] - (inputs["pet"][1] if "pet" in inputs else 0)
        notes = mapping.standardized_notes(
            request["index"], kwargs, times, values.tolist(), request["inputs"]["precip"]["units"]
        )
    assert result["effective_method"] == effective
    assert result["warnings"] == notes


def test_a_record_cut_inside_the_calibration_years_is_frozen_to_the_month() -> None:
    """The record runs from July 2001 to June 2011; xclim fits what it has of 2001/2011."""
    result, times, _ = _expected("spi_gamma_app_midyear")
    assert (times[0], times[-1]) == ("2001-07", "2011-06")
    assert result["effective_method"]["calibration_period"] == "2001-07/2011-06"


def _gamma_app_reference(case: str) -> tuple[list[str], np.ndarray]:
    """SPI or SPEI on xclim's gamma APP route with floc=0, computed without xclim.

    Per calendar month, Thom's estimate on the calibration means above 0. SPI adds the zero mass
    n0 / n and scores a zero from it alone; SPEI has no zero mass, so a mean of 0 or less has a
    cumulative probability of 0. Both are clipped to +-8.21. The means are summed left to right,
    which is bit-identical to xclim's rolling mean at the fixtures' zero-boundary steps.
    """
    request = contract.read_request(FIXTURES / case / "request.json")
    positions, inputs = request["positions"], _inputs(case)
    assert (positions["distribution"], positions["estimator"]) == ("gamma", "thom_closed_form")
    times, values = inputs["precip"]
    if "pet" in inputs:
        values = values - inputs["pet"][1]
    window, spi = positions["scale"], request["index"] == "spi"
    means = np.array(
        [math.nan] * (window - 1)
        + [sum(values[i - window + 1 : i + 1]) / window for i in range(window - 1, len(values))]
    )
    first, last = positions["calibration_period"].split("/")
    calibration = np.array([first <= label[:4] <= last for label in times])
    month = np.array([label[5:7] for label in times])
    out = np.full(len(times), math.nan)
    for name in sorted(set(month)):
        sample = means[(month == name) & calibration & np.isfinite(means)]
        positive = sample[sample > 0]
        zero_mass = 1 - len(positive) / len(sample) if spi else 0.0
        if len(positive) >= 2:
            mean = math.fsum(positive) / len(positive)
            a_stat = math.log(mean) - math.fsum(np.log(positive)) / len(positive)
            alpha = (1 + math.sqrt(1 + 4 * a_stat / 3)) / (4 * a_stat)
            fitted = stats.gamma.cdf(means, alpha, scale=mean / alpha)
        else:
            fitted = np.full(len(times), math.nan)  # NaN parameters
        cdf = np.where(means > 0, zero_mass + (1 - zero_mass) * fitted, zero_mass if spi else 0.0)
        cdf = np.where(np.isfinite(means), cdf, math.nan)
        out[month == name] = np.clip(stats.norm.ppf(cdf), -8.21, 8.21)[month == name]
    return times, out


@pytest.mark.parametrize(
    "case", ["spi_gamma_app", "spi_gamma_app_dry_season", "spi_gamma_app_midyear", "spei_gamma_app_zero_budget"]
)
def test_frozen_gamma_app_equals_thom_computed_without_xclim(case: str) -> None:
    times, reference = _gamma_app_reference(case)
    _, out_times, frozen = _expected(case)
    assert out_times == times
    np.testing.assert_array_equal(np.isnan(frozen), np.isnan(reference))
    # observed at most 3.3e-14, in the SPEI case, where a budget near 0 makes Thom's A large
    np.testing.assert_allclose(frozen, reference, rtol=0, atol=1e-12)


def test_a_dry_season_scores_its_zeros_at_the_upper_bound() -> None:
    """August's windows are all zero: no fit, a zero mass of 1, so the zeros score +8.21 (the warning)."""
    result, times, spi = _expected("spi_gamma_app_dry_season")
    (note,) = result["warnings"]
    assert "calendar month(s) 08" in note
    assert "zeros are still scored" in note
    augusts = [i for i, label in enumerate(times) if label.endswith("-08")]
    assert spi[augusts].tolist() == [8.21] * len(augusts)


def test_the_zero_budget_warning_counts_exactly_the_steps_at_the_lower_bound() -> None:
    """Budgets of +0.0, -0.0, +-0.9 and float residues of +-3.7e-17 around the floc=0 boundary.

    A mean of 0 or less is outside the fit and scores -8.21; a mean a hair above 0 is inside it.
    The adapter's count must find the same steps xclim does, so its arithmetic must round as xclim's.
    """
    result, times, spei = _expected("spei_gamma_app_zero_budget")
    inputs = _inputs("spei_gamma_app_zero_budget")
    budget = inputs["precip"][1] - inputs["pet"][1]
    means = {times[i]: sum(budget[i - 2 : i + 1]) / 3 for i in range(2, len(times))}
    assert means["2003-06"] == 0.0
    assert means["2005-06"] == 0.0
    assert math.copysign(1, budget[times.index("2004-05")]) == -1  # a budget of -0.0
    assert -1e-16 < means["2006-06"] < 0 < means["2009-06"] < 1e-16
    assert (means["2008-06"], means["2007-06"]) == pytest.approx((-0.3, 0.3))

    outside = sorted(label for label, value in means.items() if value <= 0)
    assert outside == ["2003-06", "2004-06", "2005-06", "2006-06", "2008-06"]
    (note,) = result["warnings"]
    assert f"{len(outside)} step(s)" in note
    assert sorted(times[i] for i in np.flatnonzero(spei == -8.21)) == outside
    assert spei[times.index("2009-06")] > -8.21  # +3.7e-17 is fitted, and scores finitely


def test_frozen_da02_takes_a_daily_rate_as_30_4375_days_a_month() -> None:
    """The warning in numbers. DA02 is 0.0013 Ra (tas + 17) (tr - 0.0123 P)^0.76, P in mm/month.

    2001 and 2002 share temperatures and day counts, so in each calendar month only P differs and
    PET_2002 / PET_2001 is ((tr - 0.0123 P_2002) / (tr - 0.0123 P_2001))^0.76.
    """
    inputs = _inputs("pet_da02_monthly_rate")
    _, times, pet = _expected("pet_da02_monthly_rate")
    tr = inputs["tasmax"][1] - inputs["tasmin"][1]
    rate = inputs["pr"][1]
    np.testing.assert_array_equal(inputs["tasmin"][1][:12], inputs["tasmin"][1][12:])
    days = np.array([calendar.monthrange(int(t[:4]), int(t[5:]))[1] for t in times], dtype=float)

    def ratio(month_days: np.ndarray) -> np.ndarray:
        ab = tr - 0.0123 * rate * month_days
        assert (ab > 0).all()
        return (ab[12:] / ab[:12]) ** 0.76

    np.testing.assert_allclose(pet[12:] / pet[:12], ratio(np.full(24, 30.4375)), rtol=1e-12)
    # with each month's own length February would differ by several percent
    assert abs(ratio(days)[1] / ratio(np.full(24, 30.4375))[1] - 1) > 0.02


def test_xclim_ml_spi_equals_a_scipy_fit_with_the_zero_mass() -> None:
    times, precip = _inputs("spi_gamma_ml")["precip"]
    _, _, spi = _expected("spi_gamma_ml")
    means = np.convolve(precip, np.ones(3), mode="valid") / 3  # from the third month on
    for month in range(12):
        steps = np.arange(2, len(times))[np.arange(2, len(times)) % 12 == month]
        values = means[steps - 2]
        positive = values[values > 0]
        alpha, _, beta = stats.gamma.fit(positive, floc=0)
        zero_mass = 1 - len(positive) / len(values)
        cdf = np.where(values > 0, zero_mass + (1 - zero_mass) * stats.gamma.cdf(values, alpha, scale=beta), zero_mass)
        # with floc=0 scipy solves for the gamma shape by root finding, to about 1e-12
        np.testing.assert_allclose(spi[steps], stats.norm.ppf(cdf), rtol=0, atol=1e-9)


def test_frozen_spei_orders_each_calendar_month_by_its_water_budget() -> None:
    """The fisk parameters have no independent reference; the water budget does (a monotone transform)."""
    inputs = _inputs("spei_fisk_ml")
    times, precip = inputs["precip"]
    budget = precip - inputs["pet"][1]
    _, _, spei = _expected("spei_fisk_ml")
    means = np.concatenate([[np.nan, np.nan], np.convolve(budget, np.ones(3), mode="valid") / 3])
    for month in range(12):
        steps = [i for i in range(2, len(times)) if i % 12 == month]
        np.testing.assert_array_equal(np.argsort(spei[steps]), np.argsort(means[steps]))


@pytest.mark.parametrize("target", ["2007-08", "2003-08"])
def test_xclim_spi_equals_the_value_computed_by_hand(target: str) -> None:
    """The done-when of issue 1614: the call of xclim's docstring example on its documented route.

    `standardized_precipitation_index(pr, freq="MS", window=3, dist="gamma", method="APP",
    fitkwargs={"floc": 0})`, calibrated on the whole record. August of 2003 has an all-zero
    window and August of 2007 does not, so both branches of the zero mixture are checked.
    """
    times, precip = _inputs("spi_gamma_app")["precip"]
    result, out_times, spi = _expected("spi_gamma_app")
    assert out_times == times

    # xclim's accumulation is the rolling mean of three months
    means = {times[i]: math.fsum(precip[i - 2 : i + 1]) / 3 for i in range(2, len(times))}
    augusts = [value for label, value in means.items() if label.endswith("-08")]
    positive = [v for v in augusts if v > 0]
    assert 0 < len(positive) < len(augusts)  # the fixture exercises the zero mass
    # Thom (1958): A = ln(mean) - mean(ln), alpha = (1 + sqrt(1 + 4A/3)) / (4A), beta = mean / alpha
    mean = math.fsum(positive) / len(positive)
    a_stat = math.log(mean) - math.fsum(math.log(v) for v in positive) / len(positive)
    alpha = (1 + math.sqrt(1 + 4 * a_stat / 3)) / (4 * a_stat)
    beta = mean / alpha
    zero_mass = (len(augusts) - len(positive)) / len(augusts)  # n0 / n

    value = means[target]
    cdf = zero_mass + (1 - zero_mass) * float(stats.gamma.cdf(value, alpha, scale=beta)) if value > 0 else zero_mass
    by_hand = float(stats.norm.ppf(cdf))

    # about 30 float64 operations on well-conditioned data (A near 0.1, CDF away from 0 and 1)
    assert spi[times.index(target)] == pytest.approx(by_hand, abs=1e-12, rel=0)


def test_app_with_location_zero_reproduces_climate_indices() -> None:
    """xclim documents this route to reproduce `climate_indices`, apart from its wider output bound."""
    times, precip = _inputs("spi_gamma_app")["precip"]
    _, _, frozen = _expected("spi_gamma_app")
    first, last = int(times[0][:4]), int(times[-1][:4])
    ours = climate_indices.spi(
        precip,
        scale=3,
        distribution=Distribution.gamma,
        data_start_year=first,
        calibration_year_initial=first,
        calibration_year_final=last,
        periodicity=Periodicity.monthly,
    )
    np.testing.assert_array_equal(np.isnan(ours), np.isnan(frozen))
    assert np.nanmax(np.abs(ours)) < 3.09  # the library bounds SPI there, xclim at 8.21: compare every value
    # the 3-month sum and mean differ in the last bits; observed difference 1.1e-14
    np.testing.assert_allclose(frozen, ours, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("case", ["pet_tw48", "pet_hg85"])
def test_frozen_pet_has_no_unit_or_calendar_slip(case: str) -> None:
    inputs = _inputs(case)
    _, times, frozen = _expected(case)
    if case == "pet_tw48":
        input_times, tas = inputs["tas"]
        ours = climate_indices.pet_thornthwaite(tas, 40.0, int(input_times[0][:4]))
        # xclim's TW48 has no days/30 factor and `climate_indices` has one; put it into the frozen
        # values. A 30-day month in the adapter would then leave February 2004 about 3% off.
        frozen = frozen * [calendar.monthrange(int(t[:4]), int(t[5:]))[1] / 30 for t in times]
        assert "2004-02" in times  # a leap February
    else:
        input_times, tasmin = inputs["tasmin"]
        ours = climate_indices.pet_hargreaves(tasmin, inputs["tasmax"][1], 40.0)
    assert times == input_times
    # What remains is formula detail (day length, one coefficient), which REFIMPL-21 studies.
    # Observed within 0.993 to 1.018; a unit slip is a factor of 28 or more.
    ratio = frozen / ours
    assert ratio.min() > 0.98
    assert ratio.max() < 1.025


# --- live rerun of the pinned adapter ---

needs_adapter_env = pytest.mark.skipif(
    not (ADAPTER_DIR / ".venv").is_dir() or shutil.which("uv") is None,
    reason="the xclim adapter environment is not built (see intercomparison/adapters/xclim/README.md)",
)


def _in_adapter_env(code: str) -> str:
    command = ["uv", "run", "--locked", "--offline", "--project", str(ADAPTER_DIR), "python", "-c", code]
    return subprocess.run(command, check=True, capture_output=True, text=True, cwd=ADAPTER_DIR).stdout


@needs_adapter_env
def test_live_pr_units_are_read_by_xclims_registry() -> None:
    units = {
        "mm/month": "per_month",
        "mm month-1": "per_month",
        "kg m-2 month-1": "per_month",
        "mm/d": "rate",
        "kg m-2 s-1": "rate",
        "mm": "not_rate",
        "kg m-2": "not_rate",
        "degC": "not_rate",
    }
    code = f"import adapter; print(*(adapter._precip_unit_kind(u) for u in {list(units)!r}))"
    assert _in_adapter_env(code).split() == list(units.values())
    assert {unit: PR_UNIT_KINDS[unit] for unit in PR_UNIT_KINDS} == {unit: units[unit] for unit in PR_UNIT_KINDS}


@needs_adapter_env
@pytest.mark.parametrize("case", CASES)
def test_live_adapter_reproduces_the_frozen_output(case: str, tmp_path: Path) -> None:
    subprocess.run(
        ["uv", "run", "--locked", "--offline", "--project", str(ADAPTER_DIR), "python", str(ADAPTER_DIR / "adapter.py")]
        + ["run", str(FIXTURES / case / "request.json"), str(tmp_path)],
        check=True,
    )
    frozen_result, frozen_times, frozen = _expected(case)
    result = contract.read_result(tmp_path / "result.json")
    for key in ("version", "effective_method", "warnings"):
        assert result[key] == frozen_result[key], key
    # the lock pins the packages, not the Python patch release
    assert {**result["software"], "python": None} == {**frozen_result["software"], "python": None}
    ((name, entry),) = result["outputs"].items()
    times, values = contract.read_entry_series(tmp_path, entry, name)
    assert times == frozen_times
    # Not a hash: another platform can change last bits. The free-location fisk fit is scipy's
    # Nelder-Mead, which stops at xtol = ftol = 1e-4, so a last-bit change can move it about that
    # much. With floc=0 the gamma shape is a root find (observed APP against ML: up to 5e-4).
    tolerance = {"spei_fisk_ml": 1e-3, "spi_gamma_ml": 1e-9}.get(case, 1e-12)
    np.testing.assert_allclose(np.asarray(values), frozen, rtol=tolerance, atol=tolerance)
