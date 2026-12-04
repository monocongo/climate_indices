"""Offline tests of the provider adapters (REFIMPL-15, issue 1617).

Requests and responses have the providers' recorded shapes and synthetic values: no provider data,
network, credential or Earth Engine package is needed.
"""

from __future__ import annotations

import io
import json
import sys
import urllib.error
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from tests import intercomparison_adapters as adapters

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "intercomparison"))
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402
import providers  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402

pilot = providers.pilot
climate_engine = adapters.load_module(
    "climate_engine_adapter", ROOT / "intercomparison" / "adapters" / "climate_engine_adapter.py"
)
reproduce = adapters.load_module(
    "refimpl_15_reproduce", ROOT / "intercomparison" / "studies" / "refimpl-15-providers" / "reproduce.py"
)
gridmet_drought = adapters.load_module(
    "gridmet_drought_adapter", ROOT / "intercomparison" / "adapters" / "gridmet_drought_adapter.py"
)

SECRET = "not-a-real-key"
POINTS = [list(point) for point in pilot.CE_POINTS]
BBOX = list(pilot.PILOT_BBOX)


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A temporary cache, no credential, and no network unless a test provides one."""

    def refuse(*_: Any, **__: Any) -> Any:
        raise AssertionError("a provider was called")

    monkeypatch.setattr(providers, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(pilot, "_open_request", refuse)
    monkeypatch.setattr(pilot, "initialize_ee", refuse)
    monkeypatch.setattr(pilot.time, "sleep", lambda _: None)
    monkeypatch.delenv("CE_API_KEY", raising=False)
    yield


def _response(body: dict[str, Any], dates: tuple[str, ...] = ("2000-01-30", "2000-02-29")) -> dict[str, Any]:
    """The recorded response shape: one block per coordinate, -9999 for a missing observation."""
    return {
        "Data": [
            {
                "Metadata": {"DRI_OBJECTID": json.dumps(point)},
                "Data": [
                    {"Date": day, body["variable"]: -9999 if n else point[1] / 100} for n, day in enumerate(dates)
                ],
            }
            for point in json.loads(body["coordinates"])
        ]
    }


def _provider(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    bodies: list[dict[str, Any]] = []

    def answer(request: Any, timeout: float) -> Any:
        bodies.append(json.loads(request.data))
        return io.BytesIO(json.dumps(_response(bodies[-1])).encode())

    monkeypatch.setattr(pilot, "_open_request", answer)
    monkeypatch.setenv("CE_API_KEY", SECRET)
    return bodies


def _plan(variables: tuple[str, ...] = ("spi",), days: tuple[int, ...] = (30,)) -> list[Any]:
    return providers.plan_requests(variables, days, pilot.CE_POINTS)


def test_plan_sends_at_most_two_coordinates() -> None:
    plan = _plan(("spi", "spei", "eddi"), (30, 90, 180, 365))
    assert len(plan) == 24
    assert [len(json.loads(request.body["coordinates"])) for request in plan[:2]] == [2, 1]
    assert len({request.path for request in plan}) == 24


def test_request_body_is_the_pilot_body() -> None:
    assert providers.plan_requests(("spi",), (90,), pilot.CE_POINTS[:2])[0].body == pilot.standard_index_body(
        "spi", 90, pilot.CE_POINTS[:2]
    )


def test_plan_over_the_cap_is_refused_before_any_call(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(providers.BudgetExceededError, match="2 requests.*cap of 1"):
        providers.fetch_requests(_plan(), cap=1)
    assert "2 to send" in capsys.readouterr().err


def test_retries_count_against_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def busy(request: Any, timeout: float) -> Any:
        calls.append(request)
        raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(pilot, "_open_request", busy)
    monkeypatch.setenv("CE_API_KEY", SECRET)
    with pytest.raises(providers.BudgetExceededError, match="cap of 2"):
        providers.fetch_requests(_plan(), cap=2)
    assert len(calls) == 2


def test_cache_hit_makes_no_call_and_holds_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies = _provider(monkeypatch)
    assert providers.fetch_requests(_plan(), cap=2) == 2
    assert len(bodies) == 2
    assert not any(SECRET in request.path.read_text() for request in _plan())

    def refuse(*_: Any) -> Any:
        raise AssertionError("a cached request was sent")

    monkeypatch.setattr(pilot, "_open_request", refuse)
    monkeypatch.delenv("CE_API_KEY")
    assert providers.fetch_requests(_plan(), cap=0) == 0


def test_missing_key_is_reported() -> None:
    with pytest.raises(SystemExit, match="CE_API_KEY"):
        providers.fetch_requests(_plan(), cap=2)


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        ({"Data": []}, "did not return exactly the requested points"),
        ({"Data": [], "echo": SECRET}, "echoes the API key"),
    ],
)
def test_unusable_response_is_not_cached(monkeypatch: pytest.MonkeyPatch, answer: dict[str, Any], message: str) -> None:
    monkeypatch.setattr(pilot, "_open_request", lambda *_: io.BytesIO(json.dumps(answer).encode()))
    monkeypatch.setenv("CE_API_KEY", SECRET)
    with pytest.raises(RuntimeError, match=message):
        providers.fetch_requests(_plan(), cap=2)
    assert not any(request.path.exists() for request in _plan())


def _write_request(directory: Path, index: str, positions: dict[str, Any]) -> list[str]:
    contract.write_json(
        directory / "request.json",
        {"schema_version": 1, "study": "test", "unit": "points", "index": index, "positions": positions, "inputs": {}},
    )
    return ["run", str(directory / "request.json"), str(directory / "out")]


def test_climate_engine_adapter_writes_one_series_per_point(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _provider(monkeypatch)
    positions = {
        "accumulation_days": 30,
        "points": POINTS,
        "calibration_years": [1981, 2016],
        "comparison_years": [1981, 2024],
        "distribution": "nonparametric",
        "request_cap": 2,
    }
    argv = _write_request(tmp_path, "spi", positions)
    assert climate_engine.main(argv) == 0
    result = contract.read_result(tmp_path / "out" / "result.json")
    assert contract.diff_method(positions, result["effective_method"]) == []
    assert sorted(result["outputs"]) == ["spi_p0", "spi_p1", "spi_p2"]
    times, values = contract.read_entry_series(tmp_path / "out", result["outputs"]["spi_p2"], "spi_p2")
    assert times == ["2000-01-30", "2000-02-29"]
    assert values[0] == pytest.approx(POINTS[2][1] / 100)
    assert np.isnan(values[1])
    assert SECRET not in (tmp_path / "out" / "result.json").read_text()

    # the series samples at month ends as the pilot does, and a rerun is served by the cache alone
    sampled = pilot.sample_at_month_ends(pd.Series(values, index=pd.to_datetime(times)), pilot.month_ends(2000, 2000))
    assert sampled[0] == values[0]
    assert np.isnan(sampled[1:]).all()
    monkeypatch.delenv("CE_API_KEY")
    positions["request_cap"] = 0
    assert climate_engine.main(_write_request(tmp_path, "spi", positions)) == 0
    again = contract.read_result(tmp_path / "out" / "result.json")
    assert again["effective_method"]["values_sha256"] == result["effective_method"]["values_sha256"]


@pytest.mark.parametrize(
    "change",
    [
        {"distribution": "gamma"},
        {"points": []},
        {"points": [[-84.0, 34.5], [-84.0, 34.5]]},
        {"points": [[-200.0, 34.5]]},
        {"accumulation_days": 0},
        {"request_cap": -1},
        {"request_cap": True},
    ],
)
def test_climate_engine_adapter_refuses_bad_positions(tmp_path: Path, change: dict[str, Any]) -> None:
    positions = {
        "accumulation_days": 30,
        "points": POINTS,
        "calibration_years": [1981, 2016],
        "comparison_years": [1981, 2024],
        "distribution": "nonparametric",
        "request_cap": 2,
    } | change
    with pytest.raises(contract.ContractError):
        climate_engine.main(_write_request(tmp_path, "spi", positions))


def test_unknown_position_is_not_reported_as_applied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _earth_engine(monkeypatch)
    positions = {"scale": 1, "bbox": BBOX, "points": POINTS, "pentad_shift_days": 0, "plotting_position": "tukey"}
    assert gridmet_drought.main(_write_request(tmp_path, "spi", positions)) == 0
    result = contract.read_result(tmp_path / "out" / "result.json")
    (warning,) = contract.diff_method(positions, result["effective_method"])
    assert "'plotting_position'" in warning


def test_empty_inputs_need_an_opt_in(tmp_path: Path) -> None:
    _write_request(tmp_path, "spi", {"scale": 1})
    with pytest.raises(contract.ContractError, match="'inputs' must not be empty"):
        contract.read_request(tmp_path / "request.json")
    assert contract.read_request(tmp_path / "request.json", needs_inputs=False)["inputs"] == {}


def test_pentad_shift_moves_the_selected_pentad() -> None:
    stamps = pd.to_datetime(["2000-01-25", "2000-01-30", "2000-02-24", "2000-02-29"]).as_unit("ms").asi8
    months = pilot.month_ends(2000, 2000)[:2]
    assert pilot.last_pentad_index_per_month(stamps, months) == [1, 3]
    assert pilot.last_pentad_index_per_month(stamps, months, shift_days=4) == [0, 2]


def _field(bands: tuple[str, ...], years: tuple[int, int]) -> xr.Dataset:
    times = [month.last_day for month in pilot.month_ends(*years)]
    coords = {"time": np.asarray(times, dtype="datetime64[ns]"), "x": [-84.9, -84.4, -84.0], "y": [34.5, 33.0, 30.7]}
    shape = (len(times), 3, 3)
    values = np.arange(np.prod(shape), dtype="float32").reshape(shape)
    values[0, 0, 0] = np.nan
    return xr.Dataset({band: (("time", "x", "y"), values + n) for n, band in enumerate(bands)}, coords=coords)


def _earth_engine(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    shifts: list[int] = []

    def drought(ee: Any, months: Any, grid: Any, manifest: Any = None, shift_days: int = 0) -> Any:
        shifts.append(shift_days)
        return _field(("spi30d",), pilot.COMPARISON_YEARS) + shift_days, {"pentads_read": 528.0}

    monkeypatch.setattr(providers, "_earth_engine", lambda: (None, {}))
    monkeypatch.setattr(pilot, "crop_grid_to_bbox", lambda native, bbox: native)
    monkeypatch.setattr(pilot, "collection_revision", lambda ee, asset: "2026-01-01T00:00:00Z")
    monkeypatch.setattr(
        pilot,
        "open_monthly_gridmet",
        lambda ee, bbox, grid: _field(("precipitation", "reference_et", "alfalfa_et"), pilot.INPUT_YEARS),
    )
    monkeypatch.setattr(pilot, "open_drought_reference", drought)
    return shifts


def test_gridmet_drought_adapter_reads_once_then_from_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shifts = _earth_engine(monkeypatch)
    positions = {"scale": 1, "bbox": BBOX, "points": POINTS, "pentad_shift_days": 0}
    assert gridmet_drought.main(_write_request(tmp_path, "spi", positions)) == 0
    result = contract.read_result(tmp_path / "out" / "result.json")
    assert contract.diff_method(positions, result["effective_method"]) == []
    assert result["effective_method"]["grid_cells"] == POINTS
    assert len(result["outputs"]) == 12  # product and three inputs at three points
    times, values = contract.read_entry_series(tmp_path / "out", result["outputs"]["drought_p0"], "drought_p0")
    assert times[:2] == ["1981-01-31", "1981-02-28"]
    # POINTS[0] is (-84.9, 30.7): x position 0, y position 2
    assert values[:2] == [2.0, 11.0]
    collections = result["effective_method"]["collections"]
    assert collections[pilot.DROUGHT_COLLECTION]["revision"] == "2026-01-01T00:00:00Z"
    assert len(collections[pilot.DAILY_COLLECTION]["values_sha256"]) == 64

    def refuse() -> Any:
        raise AssertionError("Earth Engine was read again")

    monkeypatch.setattr(providers, "_earth_engine", refuse)
    assert gridmet_drought.main(_write_request(tmp_path, "spi", positions)) == 0
    assert contract.read_result(tmp_path / "out" / "result.json")["outputs"] == result["outputs"]
    assert shifts == [0]

    # another shift is another request
    monkeypatch.setattr(providers, "_earth_engine", lambda: (None, {}))
    gridmet_drought.main(_write_request(tmp_path, "spi", positions | {"pentad_shift_days": 4}))
    assert shifts == [0, 4]


@pytest.mark.parametrize(
    "change",
    [{"points": [[-90.0, 30.7]]}, {"scale": 2}, {"pentad_shift_days": 5}, {"bbox": [-83.0, 29.5, -85.0, 35.0]}],
)
def test_gridmet_drought_adapter_refuses_bad_positions(tmp_path: Path, change: dict[str, Any]) -> None:
    positions = {"scale": 1, "bbox": BBOX, "points": POINTS, "pentad_shift_days": 0} | change
    with pytest.raises(contract.ContractError):
        gridmet_drought.main(_write_request(tmp_path, "spi", positions))


def test_altered_field_cache_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _earth_engine(monkeypatch)
    providers.read_gridmet_inputs(pilot.PILOT_BBOX)
    (path,) = (providers.CACHE_DIR / "earthengine").glob("*.nc")
    altered = xr.load_dataset(path, engine="h5netcdf")
    altered["precipitation"][1, 1, 1] += 1
    altered.to_netcdf(path, engine="h5netcdf")
    with pytest.raises(RuntimeError, match="does not match its recorded SHA-256"):
        providers.read_gridmet_inputs(pilot.PILOT_BBOX)


def test_reproduction_differences_fail_closed() -> None:
    nan = float("nan")
    found = reproduce.differences(
        {"same": 1.0, "both": nan, "one": 1.0}, {"same": 1.0, "both": nan, "one": nan, "gone": 0.0}
    )
    assert found == {"same": 0.0, "both": 0.0, "one": float("inf"), "gone": float("inf")}
    assert not reproduce.summarize("A", {})["reproduced"]
    assert not reproduce.summarize("A", {"spi_1": {"bias": 1e-9}})["reproduced"]
    assert reproduce.summarize("A", {"spi_1": {"bias": 0.0}})["reproduced"]
