"""Offline tests of the standard_precip comparator adapter (REFIMPL-14, issue 1616).

The mapping, the README table and the frozen outputs need neither standard_precip nor its environment. The
maximum-likelihood gamma output is checked against a reference computed here with scipy alone; the L-moment
outputs, whose fits are lmoments3's, against invariants any correct SPI keeps. Where
``intercomparison/adapters/standard_precip/.venv`` exists, the adapter is also rerun and compared.
"""

from __future__ import annotations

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
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).parent.parent
ADAPTER_DIR = ROOT / "intercomparison" / "adapters" / "standard_precip"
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


mapping = _load("standard_precip_adapter_mapping", ADAPTER_DIR / "mapping.py")

CASES = tuple(sorted(path.name for path in FIXTURES.iterdir() if path.is_dir()))
MONTHS = [f"2000-{m:02d}" for m in range(1, 13)]
GAMMA_ML = {"scale": 3, "distribution": "gamma", "estimator": "ml", "calibration_period": "1990/2014"}


def _inputs(case: str) -> dict[str, tuple[list[str], np.ndarray]]:
    request = contract.read_request(FIXTURES / case / "request.json")
    series = {}
    for name, entry in request["inputs"].items():
        times, values = contract.read_entry_series(FIXTURES / case, entry, name)
        series[name] = (times, np.asarray(values))
    return series


def _expected(case: str) -> tuple[dict[str, Any], list[str], np.ndarray]:
    """The frozen result of one case, with its output hash verified."""
    directory = FIXTURES / case / "expected"
    result = contract.read_result(directory / "result.json")
    ((name, entry),) = result["outputs"].items()
    times, values = contract.read_entry_series(directory, entry, name)
    return result, times, np.asarray(values)


def _accumulated(case: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calendar month and year of each step, and the series standard_precip accumulates (the budget for SPEI)."""
    inputs = _inputs(case)
    times, values = inputs["precip"]
    if "pet" in inputs:
        values = values - inputs["pet"][1]
    scale = contract.read_request(FIXTURES / case / "request.json")["positions"]["scale"]
    rolled = np.asarray(pd.Series(values).rolling(scale).sum())  # a missing month makes the window missing
    return np.array([int(t[5:7]) for t in times]), np.array([int(t[:4]) for t in times]), rolled


def _reference_gamma_ml(case: str) -> np.ndarray:
    """Gamma SPI by maximum likelihood with the location at 0, zeros leaving the fit, from scipy alone."""
    months, _, rolled = _accumulated(case)
    out = np.full(len(rolled), np.nan)
    for month in range(1, 13):
        selected = (months == month) & np.isfinite(rolled)
        data = rolled[selected]
        p0 = (data == 0).sum() / len(data)
        shape, loc, scale = stats.gamma.fit(data[data > 0], floc=0)
        cdf = p0 + (1 - p0) * stats.gamma.cdf(data, shape, loc, scale)
        cdf[data == 0] = p0
        out[selected] = stats.norm.ppf(np.clip(cdf, 1e-16, 1 - 1e-16))
    return out


# --- position-to-argument mapping ---


def test_mapping_has_a_row_for_every_method_axis() -> None:
    schema = json.loads((ROOT / "docs/research/reference-papers/method_spec.schema.json").read_text())
    assert set(schema["$defs"]["axis_id"]["enum"]) <= set(mapping.MAPPING)
    assert {row.status for row in mapping.MAPPING.values()} == {"argument", "fixed"}


def test_readme_table_matches_the_mapping() -> None:
    readme = (ADAPTER_DIR / "README.md").read_text(encoding="utf-8")
    table = readme.split("| Position | Status | standard_precip argument | Note |")[1].split("\n\n")[0]
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in table.splitlines() if line.startswith("| `")]
    assert {row[0].strip("`"): row[1:] for row in cells} == {axis: list(row) for axis, row in mapping.MAPPING.items()}


def test_gamma_maximum_likelihood_becomes_the_documented_call() -> None:
    times = [f"{1990 + i // 12}-{i % 12 + 1:02d}" for i in range(300)]
    kwargs, effective = mapping.standardized_call("spi", GAMMA_ML, times)
    assert kwargs == {
        "scale": 3,
        "dist_type": "gam",
        "fit_type": "mle",
        "freq": "M",
        "baseline_start": 1990,
        "baseline_end": 2014,
    }
    assert effective["location_offset"] == "fixed_0"
    assert effective["zero_handling"] == "mass_n0_over_n"
    assert effective["calibration_period"] == "1990/2014"


@pytest.mark.parametrize(
    ("distribution", "estimator", "dist_type", "fit_type", "location", "zeros", "bound"),
    [
        ("gamma", "ub_pwm", "gam", "lmom", "fixed_0", "mass_n0_over_n", "clip_cdf_1e-16"),
        ("gamma", "ml", "gam", "mle", "fixed_0", "mass_n0_over_n", "clip_cdf_1e-16"),
        # F(0) of a fitted-location Pearson III can be positive, so a zero does not score n0 / n
        ("pearson3", "ub_pwm", "pe3", "lmom", "fitted", "mass_n0_over_n_plus_fitted_cdf_at_zero", "clip_cdf_1e-16"),
        # lmoments3's generalized logistic declares unbounded support: beyond the fitted bound the index is NaN
        ("log_logistic", "ub_pwm", "glo", "lmom", "fitted", "none", "clip_cdf_1e-16_nan_outside_support"),
    ],
)
def test_each_accepted_pair_names_its_fit_and_what_standard_precip_fixes_for_it(
    distribution: str, estimator: str, dist_type: str, fit_type: str, location: str, zeros: str, bound: str
) -> None:
    positions = {"scale": 1, "distribution": distribution, "estimator": estimator}
    kwargs, effective = mapping.standardized_call("spei", positions, MONTHS)
    assert (kwargs["dist_type"], kwargs["fit_type"]) == (dist_type, fit_type)
    assert (effective["location_offset"], effective["zero_handling"], effective["output_bound"]) == (
        location,
        zeros,
        bound,
    )
    assert "baseline_start" not in kwargs  # no calibration_period: the whole record


def test_without_a_calibration_period_the_whole_record_is_reported() -> None:
    positions = {"scale": 3, "distribution": "gamma", "estimator": "ml"}
    assert mapping.standardized_call("spi", positions, MONTHS)[1]["calibration_period"] == "2000/2000"
    assert mapping.standardized_call("spi", positions, MONTHS[3:])[1]["calibration_period"] == "2000-04/2000-12"


def test_the_window_reported_is_the_part_of_the_record_inside_the_calibration_years() -> None:
    times = [f"{1999 + i // 12}-{i % 12 + 1:02d}" for i in range(36)]  # 1999 to 2001
    positions = {**GAMMA_ML, "calibration_period": "2000/2005"}
    kwargs, effective = mapping.standardized_call("spi", positions, times)
    assert (kwargs["baseline_start"], kwargs["baseline_end"]) == (2000, 2005)
    assert effective["calibration_period"] == "2000/2001"


def test_a_fixed_position_is_not_refused_and_the_driver_warns_about_it() -> None:
    requested = {**GAMMA_ML, "location_offset": "fitted", "zero_handling": "none", "calibration_period": "2000/2000"}
    _, effective = mapping.standardized_call("spi", requested, MONTHS)
    # one warning per differing position, in the order of the request
    assert contract.diff_method(requested, effective) == [
        "position 'location_offset': requested 'fitted', applied 'fixed_0'",
        "position 'zero_handling': requested 'none', applied 'mass_n0_over_n'",
    ]


@pytest.mark.parametrize(
    ("positions", "message"),
    [
        ({"distribution": "gamma", "estimator": "ml"}, "no 'scale' position"),
        ({"scale": 0, "distribution": "gamma", "estimator": "ml"}, "positive integer"),
        ({"scale": True, "distribution": "gamma", "estimator": "ml"}, "positive integer"),
        ({"scale": 3, "estimator": "ml"}, "no 'distribution' position"),
        ({"scale": 3, "distribution": "gamma"}, "no 'estimator' position"),
        # Thom's closed form is not one of standard_precip's two fits, so it is refused, not approximated
        ({"scale": 3, "distribution": "gamma", "estimator": "thom_closed_form"}, "not one of"),
        ({"scale": 3, "distribution": "weibull", "estimator": "ml"}, "not one of"),
        ({"scale": 3, "distribution": "pearson3", "estimator": "ml"}, "is not run by this adapter"),
        ({"scale": 3, "distribution": "log_logistic", "estimator": "ml"}, "is not run by this adapter"),
        ({**GAMMA_ML, "calibration_period": "1990-2014"}, "'YYYY/YYYY'"),
        ({**GAMMA_ML, "calibration_period": "2014/1990"}, "'YYYY/YYYY'"),
        ({**GAMMA_ML, "calibration_period": "0000/2014"}, "'YYYY/YYYY'"),
        ({**GAMMA_ML, "calibration_period": 1990}, "'YYYY/YYYY'"),
        ({**GAMMA_ML, "calibration_period": "2100/2110"}, "shares no month"),
    ],
)
def test_a_position_standard_precip_cannot_take_is_refused(positions: dict[str, Any], message: str) -> None:
    with pytest.raises(contract.ContractError, match=message):
        mapping.standardized_call("spi", positions, MONTHS)


def test_an_index_standard_precip_does_not_compute_is_refused() -> None:
    with pytest.raises(contract.ContractError, match="index"):
        mapping.standardized_call("pet", GAMMA_ML, MONTHS)


@pytest.mark.parametrize(
    ("index", "distribution", "warned"),
    [("spei", "gamma", True), ("spei", "pearson3", True), ("spei", "log_logistic", False), ("spi", "gamma", False)],
)
def test_a_positive_support_distribution_on_a_water_balance_is_run_with_a_warning(
    index: str, distribution: str, warned: bool
) -> None:
    notes = mapping.standardized_notes(index, distribution)
    assert bool(notes) is warned
    assert all("inappropriate" in note for note in notes)


def test_steps_with_an_accumulation_and_no_index_are_noted() -> None:
    assert mapping.unscored_note(0) == []
    (note,) = mapping.unscored_note(2)
    assert note.startswith("2 step(s) have a finite accumulation and a NaN index")


def test_inputs_must_be_the_ones_of_the_index_on_one_monthly_axis() -> None:
    assert mapping.check_inputs("spi", {"precip": MONTHS}, {"precip": "mm"}) == MONTHS
    both = {"precip": MONTHS, "pet": MONTHS}
    assert mapping.check_inputs("spei", both, {"precip": "mm", "pet": "mm"}) == MONTHS
    with pytest.raises(contract.ContractError, match="takes the inputs"):
        mapping.check_inputs("spei", {"precip": MONTHS}, {"precip": "mm"})
    with pytest.raises(contract.ContractError, match="share one time axis"):
        mapping.check_inputs("spei", {"precip": MONTHS, "pet": MONTHS[1:]}, {"precip": "mm", "pet": "mm"})
    with pytest.raises(contract.ContractError, match="same units"):
        mapping.check_inputs("spei", both, {"precip": "mm", "pet": "inch"})
    for invalid_unit in (None, " ", 1):
        with pytest.raises(contract.ContractError, match="same units"):
            mapping.check_inputs("spei", both, {"precip": invalid_unit, "pet": invalid_unit})
    with pytest.raises(contract.ContractError, match="consecutive calendar months"):
        mapping.check_inputs("spi", {"precip": [f"2000-01-{d:02d}" for d in range(1, 8)]}, {"precip": "mm"})


# --- frozen outputs of the pinned adapter, against references that do not use standard_precip ---


@pytest.mark.parametrize("case", CASES)
def test_frozen_result_is_intact_and_from_the_pinned_versions(case: str) -> None:
    result, times, values = _expected(case)
    assert (result["comparator"], result["version"]) == ("standard_precip", "2.0.0")
    assert result["software"]["lmoments3"] == "1.0.8"
    # a regenerated fixture with shifted labels would otherwise pass every other frozen-output test
    assert times == next(iter(_inputs(case).values()))[0]
    _, _, rolled = _accumulated(case)
    assert np.array_equal(np.isfinite(values), np.isfinite(rolled))  # NaN exactly where the window has a gap
    assert (np.abs(values[np.isfinite(values)]) < 8.3).all()  # the CDF clip bounds the index at -8.222 and +8.210


@pytest.mark.parametrize("case", CASES)
def test_frozen_effective_method_applies_what_was_requested(case: str) -> None:
    request = contract.read_request(FIXTURES / case / "request.json")
    result, _, _ = _expected(case)
    assert contract.diff_method(request["positions"], result["effective_method"]) == []


@pytest.mark.parametrize("case", CASES)
def test_frozen_metadata_is_what_the_mapping_says(case: str) -> None:
    request = contract.read_request(FIXTURES / case / "request.json")
    inputs = _inputs(case)
    units = {name: entry["units"] for name, entry in request["inputs"].items()}
    times = mapping.check_inputs(request["index"], {name: t for name, (t, _) in inputs.items()}, units)
    _, effective = mapping.standardized_call(request["index"], request["positions"], times)
    result, _, _ = _expected(case)
    assert result["effective_method"] == effective
    # pandas' own FutureWarning is raised inside standard_precip when it checks the spacing, which it does above scale 1
    pandas_warnings = [w for w in result["warnings"] if w.startswith("A future version of pandas will return")]
    assert len(pandas_warnings) == (1 if request["positions"]["scale"] > 1 else 0)
    others = [w for w in result["warnings"] if w not in pandas_warnings]
    assert others == mapping.standardized_notes(request["index"], request["positions"]["distribution"])


def test_frozen_gamma_maximum_likelihood_equals_a_scipy_fit_per_calendar_month() -> None:
    _, _, frozen = _expected("spi_gamma_ml_zero_windows")
    zeros = _accumulated("spi_gamma_ml_zero_windows")[2] == 0
    assert zeros.sum() >= 4  # the fixture has zero windows to exercise the zero mass
    np.testing.assert_allclose(
        frozen, _reference_gamma_ml("spi_gamma_ml_zero_windows"), rtol=1e-6, atol=1e-6, equal_nan=True
    )


def test_frozen_zero_accumulations_score_the_zero_mass() -> None:
    months, _, rolled = _accumulated("spi_gamma_ml_zero_windows")
    _, _, frozen = _expected("spi_gamma_ml_zero_windows")
    zero = np.isfinite(rolled) & (rolled == 0)
    for month in set(months[zero]):
        in_month = np.isfinite(rolled) & (months == month)
        p0 = (rolled[in_month] == 0).sum() / in_month.sum()
        np.testing.assert_allclose(frozen[zero & (months == month)], stats.norm.ppf(p0), rtol=1e-12)


@pytest.mark.parametrize("case", CASES)
def test_frozen_index_orders_each_calendar_month_by_its_accumulation(case: str) -> None:
    months, _, rolled = _accumulated(case)
    _, _, frozen = _expected(case)
    for month in range(1, 13):
        selected = (months == month) & np.isfinite(rolled)
        order = np.argsort(rolled[selected], kind="stable")
        assert (np.diff(frozen[selected][order]) >= 0).all()


def _gamma_maximum_likelihood_on(case: str, first_year: int, last_year: int) -> np.ndarray:
    """Gamma SPI by maximum likelihood fitted to the years given and applied to every row, from scipy alone."""
    months, years, rolled = _accumulated(case)
    reference = np.full(len(rolled), np.nan)
    for month in range(1, 13):
        selected = (months == month) & np.isfinite(rolled)
        fitting = rolled[selected & (years >= first_year) & (years <= last_year)]
        p0 = (fitting == 0).sum() / len(fitting)
        shape, loc, scale = stats.gamma.fit(fitting[fitting > 0], floc=0)
        cdf = p0 + (1 - p0) * stats.gamma.cdf(rolled[selected], shape, loc, scale)
        cdf[rolled[selected] == 0] = p0
        reference[selected] = stats.norm.ppf(np.clip(cdf, 1e-16, 1 - 1e-16))
    return reference


def test_frozen_gamma_l_moments_are_fitted_on_the_baseline_years() -> None:
    # The L-moment and maximum-likelihood estimators differ in the tails (observed on the right baseline: largest 0.28,
    # mean 0.068), so the comparison cannot be exact. The right baseline must still be the closest of the alternatives
    # an adapter could mistake it for: the whole record, a year shorter, a year later, the first 15 years. Observed
    # means: 0.068 against 0.156, 0.109, 0.091 and 0.161.
    case = "spi_gamma_ub_pwm_baseline"
    _, _, frozen = _expected(case)
    gap = {
        span: np.abs(frozen - _gamma_maximum_likelihood_on(case, *span))
        for span in [(1995, 2009), (1990, 2014), (1995, 2008), (1996, 2010), (1990, 2004)]
    }
    assert np.nanmax(gap[(1995, 2009)]) < 0.5
    right = np.nanmean(gap[(1995, 2009)])
    assert right < 0.15
    for wrong in [(1990, 2014), (1995, 2008), (1996, 2010), (1990, 2004)]:
        assert right < np.nanmean(gap[wrong]), wrong


# --- live rerun of the pinned adapter ---

needs_adapter_env = pytest.mark.skipif(
    not (ADAPTER_DIR / ".venv").is_dir() or shutil.which("uv") is None,
    reason="the standard_precip adapter environment is not built (see intercomparison/adapters/standard_precip/README.md)",
)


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
    # Not a hash: another platform can change last bits; the maximum-likelihood shape is a root find.
    np.testing.assert_allclose(np.asarray(values), frozen, rtol=1e-6, atol=1e-6, equal_nan=True)


def _run_adapter(
    directory: Path, index: str, positions: dict[str, Any], series: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Write a request over monthly series from 2000, run the pinned adapter on it, and return the verified result."""
    times = [f"{2000 + i // 12}-{i % 12 + 1:02d}" for i in range(len(next(iter(series.values()))))]
    inputs = {
        name: {
            "path": f"{name}.csv",
            "sha256": contract.write_series(directory / f"{name}.csv", times, values.tolist()),
            "units": "mm",
        }
        for name, values in series.items()
    }
    request = {
        "schema_version": contract.SCHEMA_VERSION,
        "study": "live-check",
        "unit": "synthetic",
        "index": index,
        "positions": positions,
        "inputs": inputs,
    }
    contract.write_json(directory / "request.json", request)
    command = [
        "uv",
        "run",
        "--locked",
        "--offline",
        "--project",
        str(ADAPTER_DIR),
        "python",
        str(ADAPTER_DIR / "adapter.py"),
    ]
    subprocess.run([*command, "run", str(directory / "request.json"), str(directory / "out")], check=True)
    return contract.read_result(directory / "out" / "result.json")


@needs_adapter_env
def test_live_a_positive_support_distribution_on_a_water_balance_carries_its_note(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    series = {"precip": rng.gamma(2.0, 30.0, 120).round(1), "pet": np.full(120, 40.0)}
    positions = {"scale": 3, "distribution": "gamma", "estimator": "ub_pwm"}
    result = _run_adapter(tmp_path, "spei", positions, series)
    assert mapping.standardized_notes("spei", "gamma")[0] in result["warnings"]


@needs_adapter_env
def test_live_pearson_zero_score_includes_the_fitted_cdf(tmp_path: Path) -> None:
    precip = np.random.default_rng(0).gamma(2, 30, 72)
    precip[::12] = [0, 20, 40, 60, 80, 100]
    positions = {"scale": 1, "distribution": "pearson3", "estimator": "ub_pwm"}
    result = _run_adapter(tmp_path, "spi", positions, {"precip": precip})
    _, values = contract.read_entry_series(tmp_path / "out", result["outputs"]["spi"], "spi")
    # The five nonzero January values are symmetric. Their Pearson III fit reduces to a normal distribution.
    loc, scale = 60.0, math.sqrt(math.pi) * 20.0
    p_zero = 1 / 6
    assert values[0] == pytest.approx(stats.norm.ppf(p_zero + (1 - p_zero) * stats.norm.cdf(0, loc, scale)))
    assert result["effective_method"]["zero_handling"] == "mass_n0_over_n_plus_fitted_cdf_at_zero"


@needs_adapter_env
def test_live_a_log_logistic_value_outside_the_fitted_support_is_nan_and_noted(tmp_path: Path) -> None:
    # January 2005 is below the lower bound of the log-logistic fitted to the January balances of 2000 to 2004
    balance = np.random.default_rng(0).normal(5, 2, 72)
    balance[::12] = [0, 1, 2, 3, 10, -1]
    positions = {"scale": 1, "distribution": "log_logistic", "estimator": "ub_pwm", "calibration_period": "2000/2004"}
    result = _run_adapter(tmp_path, "spei", positions, {"precip": balance, "pet": np.zeros(72)})
    _, values = contract.read_entry_series(tmp_path / "out", result["outputs"]["spei"], "spei")
    assert math.isnan(values[60])  # January 2005
    assert result["effective_method"]["output_bound"] == "clip_cdf_1e-16_nan_outside_support"
    assert any("have a finite accumulation and a NaN index" in w for w in result["warnings"])
    assert not any(w.startswith("A future version of pandas will return") for w in result["warnings"])
