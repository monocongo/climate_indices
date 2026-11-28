"""The xclim comparator adapter (REFIMPL-12, issue 1614).

xclim lives in the adapter's own locked environment, which CI does not build. CI checks the
position-to-argument mapping and the frozen outputs of the pinned adapter against references that
do not use xclim. The live rerun runs only where that environment already exists.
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

CASES = ("spi_gamma_app", "spi_gamma_ml", "spei_fisk_ml", "pet_tw48", "pet_hg85")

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
    rows = {
        cells[0].strip("` "): cells[1:3]
        for line in readme.splitlines()
        if line.startswith("| `")
        for cells in [[c.strip() for c in line.strip("|").split("|")]]
    }
    for axis, row in mapping.MAPPING.items():
        assert rows[axis] == [row.status, row.xclim_argument], axis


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


@pytest.mark.parametrize("method", ["BR65", "HG85", "MB05", "FAO_PM98", "baierrobertson65", "allen98"])
def test_daily_only_pet_methods_refuse_monthly_input(method: str) -> None:
    # xclim 1.0.0 raises nothing: BR65, HG85 and MB05 return zeros, FAO_PM98 a per-day value
    with pytest.raises(contract.ContractError, match="daily"):
        mapping.pet_call({"pet_method": method, "latitude": 40.0}, ["tasmin", "tasmax"], daily=False)


@pytest.mark.parametrize("method", ["TW48", "thornthwaite48", "DA02"])
def test_pet_methods_that_resample_take_monthly_input(method: str) -> None:
    kwargs, effective = mapping.pet_call({"pet_method": method, "latitude": 40}, ["tas"], daily=False)
    assert kwargs == {"method": method}
    assert effective == {"pet_method": method, "latitude": 40.0}


def test_mcguinness_bordne_coefficients_are_passed_and_reported() -> None:
    positions = {"pet_method": "MB05", "latitude": 40.0, "peta": 0.0147, "petb": 0.07353}
    kwargs, effective = mapping.pet_call(positions, ["tas"], daily=True)
    assert kwargs == {"method": "MB05", "peta": 0.0147, "petb": 0.07353}
    assert effective["peta"] == 0.0147
    # xclim ignores them for every other method, so they are neither passed nor reported there
    kwargs, effective = mapping.pet_call({**positions, "pet_method": "HG85"}, ["tasmin", "tasmax"], daily=True)
    assert kwargs == {"method": "HG85"}
    assert "peta" not in effective


@pytest.mark.parametrize(
    ("positions", "inputs", "match"),
    [
        ({"pet_method": "PM56", "latitude": 40.0}, ["tas"], "pet_method"),
        ({"pet_method": "TW48"}, ["tas"], "latitude"),
        ({"pet_method": "TW48", "latitude": 91.0}, ["tas"], "latitude"),
        ({"pet_method": "TW48", "latitude": math.nan}, ["tas"], "latitude"),
        ({"pet_method": "TW48", "latitude": 40.0}, ["temperature"], "temperature"),
    ],
)
def test_bad_pet_requests_are_rejected(positions: dict[str, Any], inputs: list[str], match: str) -> None:
    with pytest.raises(contract.ContractError, match=match):
        mapping.pet_call(positions, inputs, daily=True)


# --- frozen outputs of the pinned adapter, against references that do not use xclim ---


@pytest.mark.parametrize("case", CASES)
def test_frozen_result_is_intact_and_from_the_pinned_version(case: str) -> None:
    result, times, values = _expected(case)
    assert (result["comparator"], result["version"]) == ("xclim", "1.0.0")
    assert len(times) == len(values)
    assert np.isfinite(values).sum() >= len(values) - 2  # only the window start may be missing


@pytest.mark.parametrize("case", ["spi_gamma_app", "spi_gamma_ml", "spei_fisk_ml"])
def test_frozen_effective_method_applies_what_was_requested(case: str) -> None:
    requested = contract.read_request(FIXTURES / case / "request.json")["positions"]
    result, _, _ = _expected(case)
    # xclim rolls a mean; every other requested position is applied as requested
    assert contract.diff_method(requested, result["effective_method"]) == [
        "position 'accumulation': requested 'sum', applied 'mean'"
    ]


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
    clipped = np.abs(ours) >= 3.09  # the library bounds SPI at 3.09, xclim at 8.21
    assert clipped.sum() <= 2
    # the 3-month sum and mean differ in the last bits; the gamma CDF and normal PPF amplify that mildly
    np.testing.assert_allclose(frozen[~clipped], ours[~clipped], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("case", ["pet_tw48", "pet_hg85"])
def test_frozen_pet_has_no_unit_or_calendar_slip(case: str) -> None:
    inputs = _inputs(case)
    _, times, frozen = _expected(case)
    if case == "pet_tw48":
        input_times, tas = inputs["tas"]
        ours = climate_indices.pet_thornthwaite(tas, 40.0, int(input_times[0][:4]))
    else:
        input_times, tasmin = inputs["tasmin"]
        ours = climate_indices.pet_hargreaves(tasmin, inputs["tasmax"][1], 40.0)
    assert times == input_times
    # Formula details differ (REFIMPL-21 studies them). A rate/amount, per-day or seconds slip
    # is a factor of 28 or more, so a 1.25 factor separates the two.
    ratio = frozen / ours
    assert ratio.min() > 0.8
    assert ratio.max() < 1.25


# --- live rerun of the pinned adapter ---


@pytest.mark.skipif(
    not (ADAPTER_DIR / ".venv").is_dir() or shutil.which("uv") is None,
    reason="the xclim adapter environment is not built (see intercomparison/adapters/xclim/README.md)",
)
@pytest.mark.parametrize("case", CASES)
def test_live_adapter_reproduces_the_frozen_output(case: str, tmp_path: Path) -> None:
    subprocess.run(
        ["uv", "run", "--locked", "--offline", "--project", str(ADAPTER_DIR), "python", str(ADAPTER_DIR / "adapter.py")]
        + ["run", str(FIXTURES / case / "request.json"), str(tmp_path)],
        check=True,
    )
    frozen_result, frozen_times, frozen = _expected(case)
    result = contract.read_result(tmp_path / "result.json")
    for key in ("version", "effective_method", "software"):
        assert result[key] == frozen_result[key], key
    ((name, entry),) = result["outputs"].items()
    times, values = contract.read_entry_series(tmp_path, entry, name)
    assert times == frozen_times
    # Not a hash: another platform can change last bits. scipy's ML fit (Nelder-Mead) stops at
    # xtol = ftol = 1e-4, so a last-bit change there can move the result by about that much.
    tolerance = 1e-3 if case.endswith("_ml") else 1e-12
    np.testing.assert_allclose(np.asarray(values), frozen, rtol=tolerance, atol=tolerance)
