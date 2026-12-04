"""Offline tests of the provider adapters (REFIMPL-15, issue 1617).

Requests and responses have the providers' recorded shapes and synthetic values: no provider data,
network, credential or Earth Engine package is needed.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace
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
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A temporary cache, no credential, and no network unless a test provides one."""

    def refuse(*_: Any, **__: Any) -> Any:
        raise AssertionError("a provider was called")

    monkeypatch.setattr(providers, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(pilot, "_open_request", refuse)
    monkeypatch.setattr(pilot, "initialize_ee", refuse)
    monkeypatch.setattr(pilot.time, "sleep", lambda _: None)
    monkeypatch.delenv("CE_API_KEY", raising=False)


def _response(body: dict[str, Any], dates: tuple[str | None, ...] = ("2000-01-30", "2000-02-29")) -> dict[str, Any]:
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


def test_loading_the_study_leaves_adapters_and_scripts_off_the_path() -> None:
    # a fresh interpreter: other test modules put directories on this one's path
    code = (
        "import runpy, sys; before = set(sys.path); runpy.run_path(sys.argv[1]); "
        "print(*sorted(set(sys.path) - before), sep='\\n')"
    )
    run = subprocess.run([sys.executable, "-c", code, reproduce.__file__], capture_output=True, text=True, check=True)
    added = {Path(line).resolve() for line in run.stdout.splitlines()}
    root = ROOT.resolve()
    assert root / "intercomparison" in added
    assert not {root / "intercomparison" / "adapters", root / "scripts"} & added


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
    plan = _plan()
    with pytest.raises(providers.BudgetExceededError, match="2 requests.*cap of 1"):
        providers.fetch_requests(plan, cap=1)
    assert "2 to send" in capsys.readouterr().err


def test_retries_count_against_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def busy(request: Any, timeout: float) -> Any:
        calls.append(request)
        raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(pilot, "_open_request", busy)
    monkeypatch.setenv("CE_API_KEY", SECRET)
    plan = _plan()
    with pytest.raises(providers.BudgetExceededError, match="cap of 2"):
        providers.fetch_requests(plan, cap=2)
    assert len(calls) == 2


def test_cap_spans_requests_and_a_partly_cached_plan_sends_the_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    waits: list[float] = []

    def one_then_busy(request: Any, timeout: float) -> Any:
        calls.append(json.loads(request.data))
        if len(calls) > 1:
            raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, None)  # type: ignore[arg-type]
        return io.BytesIO(json.dumps(_response(calls[-1])).encode())

    monkeypatch.setattr(pilot, "_open_request", one_then_busy)
    monkeypatch.setattr(pilot.time, "sleep", waits.append)
    monkeypatch.setenv("CE_API_KEY", SECRET)
    plan = _plan()
    with pytest.raises(providers.BudgetExceededError, match="HTTP 503.*cap of 2"):
        providers.fetch_requests(plan, cap=2)
    assert len(calls) == 2
    assert not waits, "no wait for a retry the cap forbids"
    assert [request.path.exists() for request in _plan()] == [True, False]

    bodies = _provider(monkeypatch)
    assert providers.fetch_requests(_plan(), cap=1) == 1
    assert [body["coordinates"] for body in bodies] == [_plan()[1].body["coordinates"]]


def test_successful_retry_can_spend_the_cap_before_the_next_request(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _plan()
    calls = []

    def answer(request: Any, timeout: float) -> Any:
        body = json.loads(request.data)
        calls.append(body)
        if len(calls) < 3:
            raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, None)  # type: ignore[arg-type]
        return io.BytesIO(json.dumps(_response(body)).encode())

    monkeypatch.setattr(pilot, "_open_request", answer)
    monkeypatch.setenv("CE_API_KEY", SECRET)
    with pytest.raises(providers.BudgetExceededError, match="cap of 3.*is reached"):
        providers.fetch_requests(plan, cap=3)
    assert calls == [plan[0].body] * 3
    assert [request.path.exists() for request in plan] == [True, False]


def test_overlapping_fetches_have_independent_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    outer = _plan(("spi",))[:1]
    inner = _plan(("spei",))[:1]
    variables = []

    def answer(request: Any, timeout: float) -> Any:
        body = json.loads(request.data)
        variables.append(body["variable"])
        if body["variable"] == "spi":
            assert providers.fetch_requests(inner, cap=1) == 1
        return io.BytesIO(json.dumps(_response(body)).encode())

    monkeypatch.setattr(pilot, "_open_request", answer)
    monkeypatch.setenv("CE_API_KEY", SECRET)
    assert providers.fetch_requests(outer, cap=1) == 1
    assert variables == ["spi", "spei"]


def test_unreadable_body_on_the_last_allowed_request_does_not_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []
    monkeypatch.setattr(pilot, "_open_request", lambda *_: io.BytesIO(b'{"Data": ['))
    monkeypatch.setattr(pilot.time, "sleep", waits.append)
    monkeypatch.setenv("CE_API_KEY", SECRET)
    plan = _plan()[:1]
    with pytest.raises(providers.BudgetExceededError, match="JSONDecodeError.*cap of 1"):
        providers.fetch_requests(plan, cap=1)
    assert not waits


def test_error_the_pilot_does_not_retry_keeps_its_own_message(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(request: Any, timeout: float) -> Any:
        raise urllib.error.HTTPError(request.full_url, 403, "no", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(pilot, "_open_request", forbidden)
    monkeypatch.setenv("CE_API_KEY", SECRET)
    plan = _plan()[:1]
    with pytest.raises(pilot.ClimateEngineTransportError, match="HTTP 403"):
        providers.fetch_requests(plan, cap=1)


@pytest.mark.parametrize("key", ["first-half\nsecond-half", "first-half\u00e9second-half"])
def test_malformed_key_is_refused_without_naming_it(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setenv("CE_API_KEY", key)
    plan = _plan()
    with pytest.raises(pilot.ClimateEngineTransportError, match="control or non-ASCII") as error:
        providers.fetch_requests(plan, cap=2)
    assert "half" not in str(error.value)


@pytest.mark.parametrize("change", ["value", "body", "unrecorded"])
def test_altered_response_cache_is_refused(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    _provider(monkeypatch)
    providers.fetch_requests(_plan(), cap=2)
    planned = _plan()[0]
    document = contract.read_json(planned.path)
    if change == "value":
        document["response"]["Data"][0]["Data"][0]["spi"] += 1
    elif change == "body":
        document["body"]["accumulation"] = "90"
    else:
        del document["values_sha256"]
    contract.write_json(planned.path, document)
    with pytest.raises(RuntimeError, match="does not match its request"):
        providers.cached_points(planned)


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
    plan = _plan()
    with pytest.raises(SystemExit, match="CE_API_KEY"):
        providers.fetch_requests(plan, cap=2)


@pytest.mark.parametrize("dates", [("2000-01-30", "2000-01-30"), ("2000-01-30", None), ("2000-01-30", "2000-02-30")])
def test_cache_refuses_unusable_provider_dates(monkeypatch: pytest.MonkeyPatch, dates: tuple[str | None, ...]) -> None:
    planned = _plan()[:1]
    answer = _response(planned[0].body, dates)
    monkeypatch.setattr(pilot, "_open_request", lambda *_: io.BytesIO(json.dumps(answer).encode()))
    monkeypatch.setenv("CE_API_KEY", SECRET)
    with pytest.raises(RuntimeError, match="valid and unique"):
        providers.fetch_requests(planned, cap=1)
    assert not planned[0].path.exists()


@pytest.mark.parametrize(
    ("key", "answer", "message"),
    [
        (SECRET, {"Data": []}, "did not return exactly the requested points"),
        (SECRET, {"Data": [], "echo": SECRET}, "echoes the API key"),
        ('not"a\\key', {"Data": [], "echo": 'saw not"a\\key'}, "echoes the API key"),
    ],
)
def test_unusable_response_is_not_cached(
    monkeypatch: pytest.MonkeyPatch, key: str, answer: dict[str, Any], message: str
) -> None:
    monkeypatch.setattr(pilot, "_open_request", lambda *_: io.BytesIO(json.dumps(answer).encode()))
    monkeypatch.setenv("CE_API_KEY", key)
    plan = _plan()
    with pytest.raises(RuntimeError, match=message):
        providers.fetch_requests(plan, cap=2)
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
    positions.update(request_cap=0, plotting_position="tukey")
    assert climate_engine.main(_write_request(tmp_path, "spi", positions)) == 0
    again = contract.read_result(tmp_path / "out" / "result.json")
    assert again["effective_method"]["values_sha256"] == result["effective_method"]["values_sha256"]
    (warning,) = contract.diff_method(positions, again["effective_method"])
    assert "'plotting_position'" in warning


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
        {"calibration_years": [2016, 1981]},
        {"calibration_years": [1981.0, 2016]},
        {"comparison_years": [1981]},
        {"points": [[10**400, 30.7]]},
        {"points": ["12", "34"]},
        {"points": [[True, 30.7]]},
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
    argv = _write_request(tmp_path, "spi", positions)
    with pytest.raises(contract.ContractError):
        climate_engine.main(argv)


def test_unknown_position_is_not_reported_as_applied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _earth_engine(monkeypatch)
    positions = {"scale": 1, "bbox": BBOX, "points": POINTS, "pentad_shift_days": 0, "plotting_position": "tukey"}
    assert gridmet_drought.main(_write_request(tmp_path, "spi", positions)) == 0
    result = contract.read_result(tmp_path / "out" / "result.json")
    (warning,) = contract.diff_method(positions, result["effective_method"])
    assert "'plotting_position'" in warning


def test_requested_years_reach_the_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bodies = _provider(monkeypatch)
    positions = {
        "accumulation_days": 30,
        "points": POINTS[:1],
        "calibration_years": [1991, 2020],
        "comparison_years": [2000, 2001],
        "distribution": "nonparametric",
        "request_cap": 1,
    }
    assert climate_engine.main(_write_request(tmp_path, "spi", positions)) == 0
    (body,) = bodies
    assert (body["start_year"], body["end_year"]) == (1991, 2020)
    assert (body["start_date"], body["end_date"]) == ("2000-01-01", "2001-12-31")
    default = providers.plan_requests(("spi",), (30,), pilot.CE_POINTS[:1])[0]
    result = contract.read_result(tmp_path / "out" / "result.json")
    assert result["effective_method"]["request_hashes"] != [default.path.stem]


@pytest.mark.parametrize("adapter", [climate_engine, gridmet_drought])
def test_supplied_inputs_are_refused(tmp_path: Path, adapter: Any) -> None:
    sha256 = contract.write_series(tmp_path / "precip.csv", ["2000-01"], [1.0])
    argv = _write_request(tmp_path, "spi", {"scale": 1})
    request = contract.read_json(tmp_path / "request.json")
    request["inputs"] = {"precip": {"path": "precip.csv", "sha256": sha256}}
    contract.write_json(tmp_path / "request.json", request)
    with pytest.raises(contract.ContractError, match="reads the provider's data"):
        adapter.main(argv)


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
    off_centre = positions | {"points": [[-84.38, 33.2]]}
    assert gridmet_drought.main(_write_request(tmp_path, "spi", off_centre)) == 0
    near = contract.read_result(tmp_path / "out" / "result.json")
    assert near["effective_method"]["grid_cells"] == [[-84.4, 33.0]]
    # cell x position 1, y position 1: value 4 + 9 per month, plus the band's offset
    for name, offset in (("precipitation", 0.0), ("reference_et", 1.0), ("alfalfa_et", 2.0)):
        _, monthly = contract.read_entry_series(tmp_path / "out", near["outputs"][f"{name}_p0"], name)
        assert monthly[:2] == [4.0 + offset, 13.0 + offset]
    assert gridmet_drought.main(_write_request(tmp_path, "spi", positions)) == 0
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
    [
        {"points": [[-90.0, 30.7]]},
        {"scale": 2},
        {"pentad_shift_days": 5},
        {"bbox": [-83.0, 29.5, -85.0, 35.0]},
        {"bbox": [-181.0, 29.5, -83.0, 35.0]},
        {"bbox": [-(10**400), 29.5, -83.0, 35.0]},
        {"bbox": "0123"},
    ],
)
def test_gridmet_drought_adapter_refuses_bad_positions(tmp_path: Path, change: dict[str, Any]) -> None:
    positions = {"scale": 1, "bbox": BBOX, "points": POINTS, "pentad_shift_days": 0} | change
    argv = _write_request(tmp_path, "spi", positions)
    with pytest.raises(contract.ContractError):
        gridmet_drought.main(argv)


@pytest.mark.parametrize("change", ["value", "coordinates", "request", "legacy"])
def test_altered_field_cache_is_refused(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    _earth_engine(monkeypatch)
    providers.read_gridmet_inputs(pilot.PILOT_BBOX)
    directory = providers.CACHE_DIR / "earthengine"
    (path,) = directory.glob("*.nc")
    if change == "request":
        other_bbox = (-86.0, 29.5, -83.3, 35.0)
        providers.read_gridmet_inputs(other_bbox)
        (other_path,) = set(directory.glob("*.nc")) - {path}
        other_path.write_bytes(path.read_bytes())
        with pytest.raises(RuntimeError, match="does not match its recorded SHA-256"):
            providers.read_gridmet_inputs(other_bbox)
        return
    altered = xr.load_dataset(path, engine="h5netcdf")
    if change == "coordinates":
        altered = altered.assign_coords(x=altered.x + 0.1)
    elif change == "legacy":
        altered.attrs.pop("cache_sha256")
    else:
        altered["precipitation"][1, 1, 1] += 1
    altered.to_netcdf(path, engine="h5netcdf")
    with pytest.raises(RuntimeError, match="does not match its recorded SHA-256"):
        providers.read_gridmet_inputs(pilot.PILOT_BBOX)


def test_cache_install_keeps_the_first_stored_file(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "entry"
    providers._install_first(path, lambda target: target.write_text("first"))
    providers._install_first(path, lambda target: target.write_text("second"))
    assert path.read_text() == "first"
    assert list(path.parent.iterdir()) == [path]


def test_reproduction_differences_fail_closed() -> None:
    nan = float("nan")
    found = reproduce.differences(
        {"same": 1.0, "both": nan, "one": 1.0}, {"same": 1.0, "both": nan, "one": nan, "gone": 0.0}
    )
    assert found == {"same": 0.0, "both": 0.0, "one": float("inf"), "gone": float("inf")}
    assert not reproduce.summarize("A", {})["reproduced"]
    assert not reproduce.summarize("A", {"spi_1": {"bias": 1e-9}})["reproduced"]
    assert reproduce.summarize("A", {"spi_1": {"bias": 0.0}})["reproduced"]


class _Images(list):  # type: ignore[type-arg]
    """Just enough of ``ee.ImageCollection`` and ``ee.List`` for ``open_drought_reference``."""

    def filterDate(self, *_: str) -> _Images:
        return self

    def sort(self, _: str) -> _Images:
        return self

    def aggregate_array(self, _: str) -> Any:
        return SimpleNamespace(getInfo=lambda: list(self))

    def size(self) -> int:
        return len(self)

    def toList(self, _: int) -> _Images:
        return _Images(range(len(self)))

    def map(self, function: Any) -> _Images:
        return _Images(function(item) for item in self)

    def get(self, index: int) -> int:
        return int(self[index])


@pytest.mark.parametrize(("shift_days", "january"), [(0, 6), (4, 5)])
def test_drought_reference_selects_pentads_after_the_shift(
    monkeypatch: pytest.MonkeyPatch, shift_days: int, january: int
) -> None:
    months = pilot.month_ends(*pilot.COMPARISON_YEARS)
    stamps = list(pd.date_range("1981-01-01", "2024-12-31", freq="5D").as_unit("ms").asi8)
    chosen: list[int] = []

    def collection(source: Any) -> _Images:
        if isinstance(source, str):
            return _Images(stamps)
        chosen.extend(source)
        return source

    bands = tuple(f"{index}{suffix}" for suffix in pilot.SCALES.values() for index in ("spi", "spei", "eddi"))
    monkeypatch.setattr(pilot.xr, "open_dataset", lambda *_, **__: _field(bands, pilot.COMPARISON_YEARS))
    ee = SimpleNamespace(ImageCollection=collection, List=_Images)
    _, anchor = pilot.open_drought_reference(ee, months, {}, shift_days=shift_days)
    # 31 January 1981 is the seventh pentad stamp: unshifted it ends January, four days later it does not
    assert chosen[0] == january
    # offsets are measured from the shifted stamp, so a selected pentad never stands after its month end
    offsets = [
        (months[n].last_day - pd.Timestamp(stamps[i], unit="ms")).days - shift_days for n, i in enumerate(chosen)
    ]
    assert anchor["anchor_days_before_month_end_min"] == min(offsets) >= 0
    assert anchor["anchor_days_before_month_end_max"] == max(offsets)


def test_study_exit_code_follows_the_comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    months = pilot.month_ends(*pilot.COMPARISON_YEARS)
    keys = [f"{index}_{scale}" for scale in pilot.SCALES for index in reproduce.INDICES]
    zeros = _field(("zero",), pilot.COMPARISON_YEARS)["zero"] * 0
    zeros = zeros.fillna(0.0)

    def answer(request: Any, timeout: float) -> Any:
        body = json.loads(request.data)
        response = _response(body, tuple(str(month.last_day) for month in months))
        for block in response["Data"]:
            for record in block["Data"]:
                record[body["variable"]] = 0.0
        return io.BytesIO(json.dumps(response).encode())

    _earth_engine(monkeypatch)
    # main() raises the library's log level, which later tests in the same process read
    monkeypatch.setattr(pilot, "quiet_library_logs", lambda: None)
    monkeypatch.setattr(pilot, "compute_indices", lambda *_: dict.fromkeys(keys, zeros))
    bands = tuple(f"{index}{suffix}" for suffix in pilot.SCALES.values() for index in reproduce.INDICES)
    reference = xr.Dataset(dict.fromkeys(bands, zeros))
    monkeypatch.setattr(pilot, "open_drought_reference", lambda *_, **__: (reference.copy(), {"pentads_read": 528.0}))
    monkeypatch.setattr(reproduce, "_HERE", tmp_path)
    monkeypatch.setattr(reproduce, "PUBLISHED", tmp_path / "published.json")

    def publish(bias_a: float, bias_b: float) -> None:
        row = {"n": float(len(months)), "bias": bias_b}
        points = {f"{longitude},{latitude}": row for longitude, latitude in pilot.CE_POINTS}
        contract.write_json(
            tmp_path / "published.json",
            {
                "reference_a": {"spi_1": {"bias": bias_a}},
                "reference_b": {
                    "metrics": {key: {"bias": bias_b} for key in keys},
                    "detail": {key: {"points": points} for key in keys},
                },
                "collections": {"daily_input_sha256": "", "drought_input_sha256": ""},
            },
        )

    publish(0.0, 0.0)
    # the tukey path sends nothing and writes no report
    assert reproduce.main(["--spi-spei-position", "tukey"]) == 0
    assert not (tmp_path / "reproduction.json").exists()
    monkeypatch.setattr(pilot, "_open_request", answer)
    monkeypatch.setenv("CE_API_KEY", SECRET)
    assert reproduce.main([]) == 0
    report = contract.read_json(tmp_path / "reproduction.json")
    assert report["climate_engine"]["attempts_this_run"] == 24
    assert report["reference_b"]["reproduced"]
    publish(0.0, 0.1)
    assert reproduce.main([]) == 1
    report = contract.read_json(tmp_path / "reproduction.json")
    assert report["reference_a"]["reproduced"]
    assert not report["reference_b"]["reproduced"]
