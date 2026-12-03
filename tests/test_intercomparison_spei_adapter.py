"""Offline tests of the spei (Vonk) comparator adapter (REFIMPL-14, issue 1616).

The mapping, the README table and the frozen outputs need neither spei nor its environment. The frozen
outputs are checked against references computed here with scipy alone. Where
``intercomparison/adapters/vonk_spei/.venv`` exists, the adapter is also rerun and compared.
"""

from __future__ import annotations

import json
import math
import sys
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tests import intercomparison_adapters as adapters

ROOT = Path(__file__).parent.parent
ADAPTER_DIR = ROOT / "intercomparison" / "adapters" / "vonk_spei"
FIXTURES = ADAPTER_DIR / "fixtures"
sys.path.insert(0, str(ROOT / "intercomparison"))
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402

mapping = adapters.load_module("vonk_spei_adapter_mapping", ADAPTER_DIR / "mapping.py")

CASES = tuple(sorted(path.name for path in FIXTURES.iterdir() if path.is_dir()))
POSITIONS = {"scale": 3, "distribution": "gamma", "zero_handling": "mass_n0_over_n"}
# The free-location fit is scipy's Nelder-Mead, which stops at 1e-4, so 1e-3 leaves margin for another platform or scipy
# release. February and March of the two gamma cases are nearly flat ridges (shape 160 to 190, location about -600 mm,
# see the README): February moves by 7e-3 for a change of 1e-14 in an accumulation, and March by 0.027 between macOS
# arm64 and Linux x86_64, so only in those months the bound is 5e-2.
TOLERANCE = 1e-3
RIDGE_TOLERANCE = 5e-2
RIDGE_MONTHS = {"spi_gamma_zero_windows": (2, 3), "spi_gamma_no_zero_mass": (2, 3)}


def _assert_close(case: str, actual: np.ndarray, expected: np.ndarray) -> None:
    """Equal NaN pattern, and every finite value within the bound of its calendar month."""
    months, _ = _accumulated(case)
    bound = np.where(np.isin(months, RIDGE_MONTHS.get(case, ())), RIDGE_TOLERANCE, TOLERANCE)
    assert np.array_equal(np.isnan(actual), np.isnan(expected))
    finite = np.isfinite(expected)
    assert (np.abs(actual[finite] - expected[finite]) <= bound[finite]).all(), np.abs(actual - expected)[finite].max()


_inputs = partial(adapters.read_inputs, FIXTURES)
_expected = partial(adapters.read_expected, FIXTURES)


def _accumulated(case: str) -> tuple[np.ndarray, np.ndarray]:
    """The calendar month of each step and the series spei accumulates: the budget for SPEI, else the precipitation."""
    inputs = _inputs(case)
    times, values = inputs["precip"]
    if "pet" in inputs:
        values = values - inputs["pet"][1]
    scale = contract.read_request(FIXTURES / case / "request.json")["positions"]["scale"]
    # Rolled by pandas, as spei does: its running sum differs from a direct sum in the last bits, and the
    # gamma fit of February in the fixtures amplifies that to 7e-3 (see the README), so the sum must be the same.
    rolled = np.asarray(pd.Series(values).rolling(scale).sum())  # a missing month makes the window missing
    return np.array([int(t[5:7]) for t in times]), rolled


def _reference(case: str, dist: Any, prob_zero: bool) -> np.ndarray:
    """SPI or SPEI as the package documents it, from scipy alone: a fit per calendar month, then the normal quantile."""
    months, rolled = _accumulated(case)
    out = np.full(len(rolled), np.nan)
    for month in range(1, 13):
        selected = (months == month) & np.isfinite(rolled)
        data = rolled[selected]
        params = dist.fit(data, scale=np.std(data))  # spei starts the optimizer at the standard deviation
        cdf = dist.cdf(data, *params)
        if prob_zero:
            p0 = (data == 0).sum() / len(data)
            cdf = p0 + (1 - p0) * cdf
            cdf[data == 0] = p0
        out[selected] = stats.norm.ppf(cdf)
    return out


# --- position-to-argument mapping ---


def test_mapping_has_a_row_for_every_method_axis() -> None:
    schema = json.loads((ROOT / "docs/research/reference-papers/method_spec.schema.json").read_text())
    assert set(schema["$defs"]["axis_id"]["enum"]) <= set(mapping.MAPPING)
    assert {row.status for row in mapping.MAPPING.values()} == {"argument", "fixed"}


def test_readme_table_matches_the_mapping() -> None:
    readme = (ADAPTER_DIR / "README.md").read_text(encoding="utf-8")
    table = readme.split("| Position | Status | spei argument | Note |")[1].split("\n\n")[0]
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in table.splitlines() if line.startswith("| `")]
    assert {row[0].strip("`"): row[1:] for row in cells} == {axis: list(row) for axis, row in mapping.MAPPING.items()}


def test_aligned_positions_become_the_call_and_the_effective_method() -> None:
    kwargs, effective = mapping.standardized_call("spi", POSITIONS)
    assert kwargs == {"timescale": 3, "dist": "gamma", "prob_zero": True, "fit_freq": "MS"}
    # the position is taken, but spei keeps the zeros in the fit, which the effective method says
    assert effective["zero_handling"] == "mass_n0_over_n_zeros_in_fit"
    assert effective["estimator"] == "ml"
    assert effective["location_offset"] == "fitted"


def test_each_index_defaults_to_the_zero_handling_spei_does() -> None:
    assert mapping.standardized_call("spi", {"scale": 1, "distribution": "gamma"})[0]["prob_zero"] is True
    kwargs, effective = mapping.standardized_call("spei", {"scale": 1, "distribution": "fisk"})
    assert kwargs["prob_zero"] is False
    assert effective["zero_handling"] == "none"


def test_a_fixed_position_is_not_refused_and_the_driver_warns_about_it() -> None:
    requested = {**POSITIONS, "estimator": "thom_closed_form", "location_offset": "fixed_0"}
    _, effective = mapping.standardized_call("spi", requested)
    # one warning per differing position, in the order of the request
    assert contract.diff_method(requested, effective) == [
        "position 'zero_handling': requested 'mass_n0_over_n', applied 'mass_n0_over_n_zeros_in_fit'",
        "position 'estimator': requested 'thom_closed_form', applied 'ml'",
        "position 'location_offset': requested 'fixed_0', applied 'fitted'",
    ]


@pytest.mark.parametrize(
    ("positions", "message"),
    [
        ({"distribution": "gamma"}, "no 'scale' position"),
        ({"scale": 0, "distribution": "gamma"}, "positive integer"),
        ({"scale": True, "distribution": "gamma"}, "positive integer"),
        ({"scale": 3.0, "distribution": "gamma"}, "positive integer"),
        ({"scale": 3}, "no 'distribution' position"),
        ({"scale": 3, "distribution": "weibull_min"}, "not one of"),
        ({"scale": 3, "distribution": "gamma", "zero_handling": "mass_n0_over_n_plus_1"}, "zero_handling"),
    ],
)
def test_a_position_spei_cannot_take_is_refused(positions: dict[str, Any], message: str) -> None:
    with pytest.raises(contract.ContractError, match=message):
        mapping.standardized_call("spi", positions)


def test_an_index_spei_does_not_compute_is_refused() -> None:
    with pytest.raises(contract.ContractError, match="index"):
        mapping.standardized_call("pet", POSITIONS)


MONTHS = [f"2000-{m:02d}" for m in range(1, 13)]


def test_inputs_must_be_the_ones_of_the_index_on_one_monthly_axis() -> None:
    adapters.check_monthly_input_rules(mapping.check_inputs)


def test_the_reported_period_is_whole_years_or_the_months_of_the_record() -> None:
    assert mapping.record_period(MONTHS) == "2000/2000"
    assert mapping.record_period(MONTHS[3:]) == "2000-04/2000-12"
    assert mapping.record_period(["1959-07", "1959-08"]) == "1959-07/1959-08"


def test_a_calendar_month_with_one_accumulation_throughout_is_noted() -> None:
    times = [f"{2000 + i // 12}-{i % 12 + 1:02d}" for i in range(48)]
    values = [float(7 + (i * 13) % 11) for i in range(48)]
    assert mapping.standardized_notes(times, values) == []
    for i in range(7, 48, 12):  # every August
        values[i] = 0.0
    (note,) = mapping.standardized_notes(times, values)
    assert "calendar month(s) 08" in note
    # One finite accumulation per calendar month is not a constant series.
    assert mapping.standardized_notes(times[:8], values[:8]) == []


def test_a_series_without_any_valid_accumulation_is_refused() -> None:
    with pytest.raises(contract.ContractError, match="no valid accumulations in the series"):
        mapping.standardized_notes(MONTHS, [math.nan] * len(MONTHS))


def test_infinite_scores_are_noted() -> None:
    assert mapping.infinite_note(0) == []
    assert "3 step(s) are infinite" in mapping.infinite_note(3)[0]


# --- frozen outputs of the pinned adapter, against references that do not use spei ---


@pytest.mark.parametrize("case", CASES)
def test_frozen_result_is_intact_and_from_the_pinned_version(case: str) -> None:
    result, times, values = _expected(case)
    assert (result["comparator"], result["version"]) == ("spei", "0.8.3")
    # a regenerated fixture with shifted labels would otherwise pass every other frozen-output test
    assert times == next(iter(_inputs(case).values()))[0]
    _, rolled = _accumulated(case)
    assert np.array_equal(np.isfinite(values), np.isfinite(rolled))  # spei drops exactly the windows with a gap
    assert not np.isinf(values).any()


# what the driver records: spei fixes the estimator and keeps zeros in the fit, whatever is requested
FROZEN_METHOD_WARNINGS = {
    "spi_gamma_zero_windows": [
        "position 'estimator': requested 'thom_closed_form', applied 'ml'",
        "position 'zero_handling': requested 'mass_n0_over_n', applied 'mass_n0_over_n_zeros_in_fit'",
    ],
    "spi_gamma_no_zero_mass": [],
    "spei_fisk_budget": [],
    "spi_lognorm": [],
}


def test_every_case_has_its_expected_method_warnings() -> None:
    assert set(FROZEN_METHOD_WARNINGS) == set(CASES)


@pytest.mark.parametrize("case", CASES)
def test_frozen_effective_method_is_what_the_driver_would_warn_about(case: str) -> None:
    request = contract.read_request(FIXTURES / case / "request.json")
    result, _, _ = _expected(case)
    assert contract.diff_method(request["positions"], result["effective_method"]) == FROZEN_METHOD_WARNINGS[case]


@pytest.mark.parametrize("case", CASES)
def test_frozen_metadata_is_what_the_mapping_says(case: str) -> None:
    request = contract.read_request(FIXTURES / case / "request.json")
    inputs = _inputs(case)
    units = {name: entry["units"] for name, entry in request["inputs"].items()}
    times = mapping.check_inputs(request["index"], {name: t for name, (t, _) in inputs.items()}, units)
    _, effective = mapping.standardized_call(request["index"], request["positions"])
    effective["calibration_period"] = mapping.record_period(times)
    result, _, _ = _expected(case)
    assert result["effective_method"] == effective
    assert result["warnings"] == []


@pytest.mark.parametrize(
    ("case", "dist", "prob_zero"),
    [
        ("spi_gamma_zero_windows", stats.gamma, True),
        ("spi_gamma_no_zero_mass", stats.gamma, False),
        ("spei_fisk_budget", stats.fisk, False),
        ("spi_lognorm", stats.lognorm, False),
    ],
)
def test_frozen_values_equal_a_scipy_fit_per_calendar_month(case: str, dist: Any, prob_zero: bool) -> None:
    _, _, frozen = _expected(case)
    # On this platform the reference equals the frozen output exactly; the bounds are for another one.
    _assert_close(case, frozen, _reference(case, dist, prob_zero))


def test_frozen_zero_accumulations_score_the_zero_mass_and_only_with_it() -> None:
    months, rolled = _accumulated("spi_gamma_zero_windows")
    _, _, with_mass = _expected("spi_gamma_zero_windows")
    _, _, without = _expected("spi_gamma_no_zero_mass")
    zero = np.isfinite(rolled) & (rolled == 0)
    assert zero.sum() >= 4  # the fixture has zero windows to exercise the position
    for month in set(months[zero]):
        in_month = np.isfinite(rolled) & (months == month)
        p0 = (rolled[in_month] == 0).sum() / in_month.sum()
        both = zero & (months == month)
        np.testing.assert_allclose(with_mass[both], stats.norm.ppf(p0), rtol=1e-12)
        # without the mass a zero is just the smallest value of a fitted distribution
        assert (without[both] < with_mass[both]).all()


@pytest.mark.parametrize("case", CASES)
def test_frozen_index_orders_each_calendar_month_by_its_accumulation(case: str) -> None:
    months, rolled = _accumulated(case)
    _, _, frozen = _expected(case)
    for month in range(1, 13):
        selected = (months == month) & np.isfinite(rolled)
        order = np.argsort(rolled[selected], kind="stable")
        assert (np.diff(frozen[selected][order]) >= 0).all()


# --- live rerun of the pinned adapter ---

needs_adapter_env = adapters.needs_adapter_env(ADAPTER_DIR)


@needs_adapter_env
@pytest.mark.parametrize("case", CASES)
def test_live_adapter_reproduces_the_frozen_output(case: str, tmp_path: Path) -> None:
    values, frozen = adapters.rerun_case(ADAPTER_DIR, case, tmp_path)
    # the flat free-location fit amplifies another platform's last bits (see TOLERANCE)
    _assert_close(case, values, frozen)


_run_adapter = partial(adapters.run_adapter, ADAPTER_DIR)


def _dry_august_request(directory: Path, distribution: str, *, august: float = 0.0) -> Path:
    """Write a 20-year SPI-1 request with one constant or missing calendar month."""
    values = np.random.default_rng(5).gamma(2.0, 30.0, 240).round(1)
    values[7::12] = august
    times = [f"{2000 + i // 12}-{i % 12 + 1:02d}" for i in range(240)]
    digest = contract.write_series(directory / "precip.csv", times, values.tolist())
    request = {
        "schema_version": contract.SCHEMA_VERSION,
        "study": "dry-august",
        "unit": "synthetic",
        "index": "spi",
        "positions": {"scale": 1, "distribution": distribution, "zero_handling": "mass_n0_over_n"},
        "inputs": {"precip": {"path": "precip.csv", "sha256": digest, "units": "mm"}},
    }
    contract.write_json(directory / "request.json", request)
    return directory / "request.json"


@needs_adapter_env
def test_live_a_gamma_month_with_nothing_to_fit_stops_the_run(tmp_path: Path) -> None:
    done = _run_adapter(_dry_august_request(tmp_path, "gamma"), tmp_path / "out")
    assert done.returncode != 0
    assert "FitError" in done.stderr
    assert not (tmp_path / "out" / "result.json").exists()


@needs_adapter_env
def test_live_missing_calendar_month_refuses_the_run_with_a_contract_error(tmp_path: Path) -> None:
    done = _run_adapter(_dry_august_request(tmp_path, "gamma", august=math.nan), tmp_path / "out")
    assert done.returncode != 0
    assert "ContractError: spei: no valid accumulations in calendar month(s) 08" in done.stderr
    assert not (tmp_path / "out" / "result.json").exists()


@needs_adapter_env
@pytest.mark.parametrize("distribution", ["fisk", "lognorm"])
def test_live_a_constant_month_scores_infinite_with_the_zero_mass_and_is_noted(
    tmp_path: Path, distribution: str
) -> None:
    done = _run_adapter(_dry_august_request(tmp_path, distribution), tmp_path / "out")
    assert done.returncode == 0, done.stderr
    result = contract.read_result(tmp_path / "out" / "result.json")
    assert result["effective_method"]["distribution"] == distribution
    times, values = contract.read_entry_series(tmp_path / "out", result["outputs"]["spi"], "spi")
    august = [v for t, v in zip(times, values, strict=True) if t[5:7] == "08"]
    assert august == [math.inf] * 20  # p0 = 1 and the inverse normal of 1
    assert any("calendar month(s) 08" in w for w in result["warnings"])
    assert any("20 step(s) are infinite" in w for w in result["warnings"])
