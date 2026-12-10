"""Tests for the ERA5 Penman-Monteith meteorology tooling (issue #1723)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
INPUTS_DOC = ROOT / "docs" / "research" / "reference-papers" / "inputs.md"
HOUR = np.timedelta64(1, "h")
# The request of the rule: 1940-01-01 00:00 UTC through 2025-01-02 23:00 UTC.
HOURS = np.arange("1940-01-01T00", "2025-01-03T00", dtype="datetime64[h]")


def _load() -> ModuleType:
    path = ROOT / "intercomparison" / "era5_pm.py"
    spec = importlib.util.spec_from_file_location("era5_pm", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["era5_pm"] = module
    spec.loader.exec_module(module)
    return module


era5 = _load()


@pytest.fixture(scope="module")
def hourly() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1723)
    n = len(HOURS)
    return {
        "t2m": rng.normal(285, 8, n).astype(np.float32),
        "d2m": rng.normal(278, 6, n).astype(np.float32),
        "sp": rng.normal(98000, 900, n).astype(np.float32),
        "u10": rng.normal(0, 4, n).astype(np.float32),
        "v10": rng.normal(0, 4, n).astype(np.float32),
        "ssrd": rng.uniform(0, 3.6e6, n).astype(np.float32),
    }


@pytest.mark.parametrize(
    ("lon", "offset"),
    [(0.0, 0), (5.25, 0), (7.49, 0), (7.5, 1), (17.9331, 1), (127.5, 9), (-119.0553, -8), (-7.5, 0), (-7.51, -1)]
    + [(180.0, 12), (-180.0, -12)],
)
def test_utc_offset_rounds_half_up_to_whole_hours(lon: float, offset: int) -> None:
    assert era5.utc_offset_hours(lon) == offset


@pytest.mark.parametrize("lon", [-119.0553, 17.9331, 127.5, 180.0, -180.0])
@pytest.mark.parametrize("day", ["1940-01-03", "1940-02-29", "1999-07-15", "2024-12-31"])
def test_daily_values_match_an_independent_selection_by_local_stamp(
    hourly: dict[str, np.ndarray], lon: float, day: str
) -> None:
    daily = era5.daily_from_hourly(HOURS, lon=lon, **hourly)
    index = int((np.datetime64(day) - era5.FIRST_DAY).astype(np.int64))
    local = HOURS + np.timedelta64(era5.utc_offset_hours(lon), "h")
    instant = local.astype("datetime64[D]") == np.datetime64(day)
    ending = (local - HOUR).astype("datetime64[D]") == np.datetime64(day)  # ssrd covers the hour ending at the stamp
    assert instant.sum() == ending.sum() == 24

    t = hourly["t2m"][instant].astype(np.float64)
    speed = np.sqrt(hourly["u10"][instant].astype(np.float64) ** 2 + hourly["v10"][instant].astype(np.float64) ** 2)
    expected = {
        "tmax": t.max(),
        "tmin": t.min(),
        "d2m": hourly["d2m"][instant].astype(np.float64).mean(),
        "sp": hourly["sp"][instant].astype(np.float64).mean(),
        "ws10": speed.mean(),
        "ssrd": hourly["ssrd"][ending].astype(np.float64).sum(),
    }
    for name, value in expected.items():
        assert daily[name].dtype == np.float32, name
        assert daily[name][index] == pytest.approx(value, rel=1e-6), name


def test_daily_series_cover_every_local_day_from_first_to_last(hourly: dict[str, np.ndarray]) -> None:
    daily = era5.daily_from_hourly(HOURS, lon=-119.0553, **hourly)
    assert set(daily) == set(era5.DAILY)
    assert {len(values) for values in daily.values()} == {31045}
    assert (era5.LAST_DAY - era5.FIRST_DAY).astype(np.int64) + 1 == 31045


def test_wind_speed_is_the_mean_of_speeds_not_the_speed_of_the_mean(hourly: dict[str, np.ndarray]) -> None:
    flip = np.where(np.arange(len(HOURS)) % 2 == 0, 5.0, -5.0).astype(np.float32)
    data = {**hourly, "u10": flip, "v10": np.zeros_like(flip)}
    daily = era5.daily_from_hourly(HOURS, lon=17.9331, **data)
    assert np.all(daily["ws10"] == np.float32(5.0))


def test_radiation_stamped_at_local_midnight_belongs_to_the_day_that_ends_there(hourly: dict[str, np.ndarray]) -> None:
    lon = 127.5
    local = HOURS + np.timedelta64(era5.utc_offset_hours(lon), "h")
    midnight = local.astype("datetime64[h]") == local.astype("datetime64[D]").astype("datetime64[h]")
    day_number = local.astype("datetime64[D]").astype(np.int64)
    ssrd = np.where(midnight, day_number, 0).astype(np.float32)
    daily = era5.daily_from_hourly(HOURS, lon=lon, **{**hourly, "ssrd": ssrd})
    first = int(era5.FIRST_DAY.astype("datetime64[D]").astype(np.int64))
    # The 00:00 stamp of day d + 1 is the last hour of day d.
    assert np.array_equal(daily["ssrd"], np.arange(first + 1, first + 1 + 31045, dtype=np.float32))


def test_a_missing_hour_stops_the_construction(hourly: dict[str, np.ndarray]) -> None:
    keep = np.arange(len(HOURS)) != 1000
    gappy = {name: values[keep] for name, values in hourly.items()}
    with pytest.raises(SystemExit, match="consecutive"):
        era5.daily_from_hourly(HOURS[keep], lon=0.0, **gappy)


def test_a_value_that_is_not_finite_stops_the_construction(hourly: dict[str, np.ndarray]) -> None:
    bad = hourly["sp"].copy()
    bad[5000] = np.nan
    with pytest.raises(SystemExit, match="not finite"):
        era5.daily_from_hourly(HOURS, lon=0.0, **{**hourly, "sp": bad})


@pytest.mark.parametrize("lon", [-180.0, -119.0553, 0.0, 17.9331, 127.5, 151.205, 180.0])
def test_the_radiation_that_ERA5_lacks_for_the_first_utc_day_is_never_read(
    hourly: dict[str, np.ndarray], lon: float
) -> None:
    # The first retrieval had ssrd = NaN for all 24 hours of 1940-01-01 and nothing else.
    lacking = hourly["ssrd"].copy()
    lacking[:24] = np.nan
    without = era5.daily_from_hourly(HOURS, lon=lon, **{**hourly, "ssrd": lacking})
    with_all = era5.daily_from_hourly(HOURS, lon=lon, **hourly)
    for name in era5.DAILY:
        assert np.array_equal(without[name], with_all[name]), name


@pytest.mark.parametrize(("lon", "cut"), [(-180.0, "end"), (180.0, "start")])
def test_a_series_that_misses_a_local_day_stops_the_construction(
    hourly: dict[str, np.ndarray], lon: float, cut: str
) -> None:
    # At -180 the last radiation stamp is 2025-01-01 12:00 UTC; at +180 the first local day starts 1940-01-02 12:00 UTC.
    keep = slice(None, -36) if cut == "end" else slice(37, None)
    short = {name: values[keep] for name, values in hourly.items()}
    with pytest.raises(SystemExit, match="does not cover"):
        era5.daily_from_hourly(HOURS[keep], lon=lon, **short)


def test_content_digest_follows_the_documented_layout() -> None:
    nodes = [(52.0, 5.25), (-33.75, 151.25)]
    series = [
        {name: np.arange(3, dtype=np.float32) + 10 * i + k for k, name in enumerate(era5.DAILY)} for i in range(2)
    ]
    expected = hashlib.sha256(np.array([52.0, 5.25, -33.75, 151.25], dtype="<f8").tobytes())
    for daily in series:
        for name in ("tmax", "tmin", "d2m", "sp", "ws10", "ssrd"):
            expected.update(daily[name].astype("<f4").tobytes())
    assert era5.content_digest(nodes, series) == expected.hexdigest()
    series[1]["ssrd"] = series[1]["ssrd"] + np.float32(1)
    assert era5.content_digest(nodes, series) != expected.hexdigest()


def test_content_digest_refuses_a_count_mismatch() -> None:
    with pytest.raises(ValueError, match="1 series for 2 nodes"):
        era5.content_digest([(0.0, 0.0), (1.0, 1.0)], [{name: np.zeros(1, np.float32) for name in era5.DAILY}])


def test_t1b_locations_are_de_bilt_then_the_four_classes() -> None:
    selection = json.loads((ROOT / "intercomparison" / "inputs" / "t1b" / "selection.json").read_text())
    names = [name for name, _, _ in era5.t1b_locations()]
    assert names == ["KNMI260"] + [c["id"] for c in selection["classes"]]
    assert len(names) == 5


def test_t3_locations_are_the_selected_cells_on_era5_nodes_in_selection_order() -> None:
    selection = json.loads((ROOT / "intercomparison" / "inputs" / "t3" / "selection.json").read_text())
    locations = era5.t3_locations()
    assert len(locations) == 1000 == sum(s["selected_cells"] for s in selection["strata"].values())
    assert len({name for name, _, _ in locations}) == 1000
    assert locations[0][0] == next(iter(selection["cells"].values()))[0]
    for _, lat, lon in locations:
        assert lat * 4 == int(lat * 4), lat  # a 0.25 degree node
        assert lon * 4 == int(lon * 4), lon


def test_the_rule_in_the_inputs_doc_names_what_the_module_builds() -> None:
    doc = INPUTS_DOC.read_text(encoding="utf-8").partition("## ERA5 meteorology")[2]
    assert doc, "inputs.md has no ERA5 meteorology section"
    for name in (*era5.DAILY, *era5.VARIABLES):
        assert f"`{name}`" in doc, name
    for text in (
        str(era5.FIRST_DAY),
        str(era5.LAST_DAY),
        "floor(lon / 15 + 0.5)",
        "1940-01-01 00:00 through 2025-01-02 23:00",
    ):
        assert text in doc, text


def test_the_request_asks_for_the_whole_period_of_one_location_as_netcdf() -> None:
    body = era5.request(52.0, 5.25)
    assert body["location"] == {"longitude": 5.25, "latitude": 52.0}
    assert body["date"] == ["1940-01-01/2025-01-02"]
    assert body["data_format"] == "netcdf"
    assert body["variable"] == list(era5.VARIABLES)


def test_a_cell_name_makes_a_file_stem_without_a_colon() -> None:
    assert era5.stem("27.75:37.75") == "27.75_37.75"
    assert era5.stem("USW00023155") == "USW00023155"


def test_fetch_refuses_a_location_that_is_not_in_the_subset() -> None:
    with pytest.raises(SystemExit, match="not a location"):
        era5.main(["fetch", "--subset", "t1b", "--out", "unused", "--only", "NOPE"])
