"""Tests for the ERA5 Penman-Monteith meteorology tooling (issue #1723)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import time
import zipfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import jsonschema
import numpy as np
import pytest
import xarray as xr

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
    assert era5.utc_offset_hours(lon=lon) == offset


@pytest.mark.parametrize("lon", [-119.0553, 17.9331, 127.5, 180.0, -180.0])
@pytest.mark.parametrize("day", ["1940-01-03", "1940-02-29", "1999-07-15", "2024-12-31"])
def test_daily_values_match_an_independent_selection_by_local_stamp(
    hourly: dict[str, np.ndarray], lon: float, day: str
) -> None:
    daily = era5.daily_from_hourly(hours=HOURS, lon=lon, **hourly)
    index = int((np.datetime64(day) - era5.FIRST_DAY).astype(np.int64))
    local = HOURS + np.timedelta64(era5.utc_offset_hours(lon=lon), "h")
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
        # One float32 ulp: the digest pins float32 bytes, so a float32 accumulation must not pass.
        np.testing.assert_array_max_ulp(daily[name][index], np.float32(value), maxulp=1)


def test_daily_series_cover_every_local_day_from_first_to_last(hourly: dict[str, np.ndarray]) -> None:
    daily = era5.daily_from_hourly(hours=HOURS, lon=-119.0553, **hourly)
    assert set(daily) == set(era5.DAILY)
    assert {len(values) for values in daily.values()} == {31045}
    assert (era5.LAST_DAY - era5.FIRST_DAY).astype(np.int64) + 1 == 31045


def test_wind_speed_is_the_mean_of_speeds_not_the_speed_of_the_mean(hourly: dict[str, np.ndarray]) -> None:
    flip = np.where(np.arange(len(HOURS)) % 2 == 0, 5.0, -5.0).astype(np.float32)
    data = {**hourly, "u10": flip, "v10": np.zeros_like(flip)}
    daily = era5.daily_from_hourly(hours=HOURS, lon=17.9331, **data)
    assert np.all(daily["ws10"] == np.float32(5.0))


def test_radiation_stamped_at_local_midnight_belongs_to_the_day_that_ends_there(hourly: dict[str, np.ndarray]) -> None:
    lon = 127.5
    local = HOURS + np.timedelta64(era5.utc_offset_hours(lon=lon), "h")
    midnight = local.astype("datetime64[h]") == local.astype("datetime64[D]").astype("datetime64[h]")
    day_number = local.astype("datetime64[D]").astype(np.int64)
    ssrd = np.where(midnight, day_number, 0).astype(np.float32)
    daily = era5.daily_from_hourly(hours=HOURS, lon=lon, **{**hourly, "ssrd": ssrd})
    first = int(era5.FIRST_DAY.astype("datetime64[D]").astype(np.int64))
    # The 00:00 stamp of day d + 1 is the last hour of day d.
    assert np.array_equal(daily["ssrd"], np.arange(first + 1, first + 1 + 31045, dtype=np.float32))


def test_a_missing_hour_stops_the_construction(hourly: dict[str, np.ndarray]) -> None:
    keep = np.arange(len(HOURS)) != 1000
    gappy = {name: values[keep] for name, values in hourly.items()}
    with pytest.raises(SystemExit, match="consecutive"):
        era5.daily_from_hourly(hours=HOURS[keep], lon=0.0, **gappy)


@pytest.mark.parametrize("name", ["t2m", "d2m", "sp", "u10", "v10", "ssrd"])
@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
def test_a_value_that_is_not_finite_stops_the_construction(
    hourly: dict[str, np.ndarray], name: str, bad_value: float
) -> None:
    bad = hourly[name].copy()
    bad[5000] = bad_value
    with pytest.raises(SystemExit, match="not finite"):
        era5.daily_from_hourly(hours=HOURS, lon=0.0, **{**hourly, name: bad})


def test_a_repeated_hour_stops_the_construction(hourly: dict[str, np.ndarray]) -> None:
    index = np.arange(len(HOURS))
    index[1001:] -= 1  # hour 1000 appears twice and the last hour is lost
    hours = HOURS[index]
    repeated = {name: values[index] for name, values in hourly.items()}
    with pytest.raises(SystemExit, match="consecutive"):
        era5.daily_from_hourly(hours=hours, lon=0.0, **repeated)


def test_a_series_with_fewer_values_than_stamps_stops_the_construction(hourly: dict[str, np.ndarray]) -> None:
    with pytest.raises(SystemExit, match="u10: 100 values for 745176 stamps"):
        era5.daily_from_hourly(hours=HOURS, lon=0.0, **{**hourly, "u10": hourly["u10"][:100]})


@pytest.mark.parametrize(("lon", "keep"), [(-180.0, slice(None, -35)), (180.0, slice(36, None))])
def test_the_shortest_series_that_covers_every_local_day_is_accepted(
    hourly: dict[str, np.ndarray], lon: float, keep: slice
) -> None:
    # One hour more is refused by the next test; here the series ends or starts exactly where the days need it.
    short = era5.daily_from_hourly(
        hours=HOURS[keep], lon=lon, **{name: values[keep] for name, values in hourly.items()}
    )
    full = era5.daily_from_hourly(hours=HOURS, lon=lon, **hourly)
    assert all(np.array_equal(short[name], full[name]) for name in era5.DAILY)


@pytest.mark.parametrize("lon", [-180.0, -119.0553, 0.0, 17.9331, 127.5, 151.205, 180.0])
def test_the_radiation_that_ERA5_lacks_for_the_first_utc_day_is_never_read(
    hourly: dict[str, np.ndarray], lon: float
) -> None:
    # The first retrieval had ssrd = NaN for all 24 hours of 1940-01-01 and nothing else.
    lacking = hourly["ssrd"].copy()
    lacking[:24] = np.nan
    without = era5.daily_from_hourly(hours=HOURS, lon=lon, **{**hourly, "ssrd": lacking})
    with_all = era5.daily_from_hourly(hours=HOURS, lon=lon, **hourly)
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
        era5.daily_from_hourly(hours=HOURS[keep], lon=lon, **short)


def test_content_digest_follows_the_documented_layout() -> None:
    entries = [
        ((52.0, 5.25), {name: np.arange(3, dtype=np.float32) + 10 * k + j for j, name in enumerate(era5.DAILY)})
        for k in range(2)
    ]
    entries[1] = ((-33.75, 151.25), entries[1][1])
    expected = hashlib.sha256()
    for node, daily in entries:
        expected.update(np.array(node, dtype="<f8").tobytes())
        for name in ("tmax", "tmin", "d2m", "sp", "ws10", "ssrd"):
            expected.update(daily[name].astype("<f4").tobytes())
    assert era5.content_digest(entries=entries) == expected.hexdigest()
    entries[1][1]["ssrd"] = entries[1][1]["ssrd"] + np.float32(1)
    assert era5.content_digest(entries=entries) != expected.hexdigest()


def test_content_digest_depends_on_the_node_as_well_as_the_values() -> None:
    daily = {name: np.zeros(2, dtype=np.float32) for name in era5.DAILY}
    assert era5.content_digest(entries=[((52.0, 5.25), daily)]) != era5.content_digest(entries=[((52.25, 5.25), daily)])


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
    assert [name for name, _, _ in locations] == [name for stratum in selection["cells"].values() for name in stratum]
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
    body = era5.request(lat=52.0, lon=5.25)
    assert body["location"] == {"longitude": 5.25, "latitude": 52.0}
    assert body["date"] == ["1940-01-01/2025-01-02"]
    assert body["data_format"] == "netcdf"
    assert body["variable"] == list(era5.VARIABLES)


def test_a_cell_name_makes_a_file_stem_without_a_colon() -> None:
    assert era5.stem(name="27.75:37.75") == "27.75_37.75"
    assert era5.stem(name="USW00023155") == "USW00023155"


def test_fetch_refuses_a_location_that_is_not_in_the_subset(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="not a location"):
        era5.main(argv=["fetch", "--subset", "t1b", "--out", str(tmp_path / "out"), "--only", "NOPE"])
    assert not (tmp_path / "out").exists()


def _write_raw(
    path: Path,
    hours: np.ndarray,
    series: dict[str, np.ndarray],
    lat: float,
    lon: float,
    *,
    units: dict[str, str] | None = None,
    members: int = 1,
    extra_member: bool = False,
    time_units: str = "seconds since 1970-01-01",
    shift_seconds: int = 0,
) -> None:
    """Write an answer in the layout of the first real retrieval: a zip holding one NetCDF."""
    seconds = hours.astype("datetime64[s]").astype(np.int64) + shift_seconds
    variables = {
        name: ("valid_time", series[name], {"units": (units or era5.HOURLY_UNITS)[name]}) for name in era5.HOURLY
    }
    coords = {
        "valid_time": ("valid_time", seconds, {"units": time_units}),
        "latitude": lat,
        "longitude": lon,
    }
    with TemporaryDirectory() as directory, zipfile.ZipFile(path, "w") as archive:
        nc = Path(directory) / "answer.nc"
        xr.Dataset(variables, coords=coords).to_netcdf(nc, engine="h5netcdf")
        for number in range(members):
            archive.write(nc, f"answer{number}.nc")
        if extra_member:
            archive.writestr("README.txt", "not a NetCDF")


@pytest.fixture(scope="module")
def raw_dir(tmp_path_factory: pytest.TempPathFactory, hourly: dict[str, np.ndarray]) -> Path:
    directory = tmp_path_factory.mktemp("era5-raw")
    _write_raw(path=directory / "FAKE.download", hours=HOURS, series=hourly, lat=52.0, lon=5.25)
    return directory


def test_read_raw_returns_the_node_the_stamps_and_the_series(raw_dir: Path, hourly: dict[str, np.ndarray]) -> None:
    lat, lon, hours, series = era5.read_raw(path=raw_dir / "FAKE.download")
    assert (lat, lon) == (52.0, 5.25)
    assert np.array_equal(hours, HOURS)
    for name in era5.HOURLY:
        assert series[name].dtype == np.float32
        assert np.array_equal(series[name], hourly[name]), name


def test_read_raw_refuses_a_unit_that_is_not_the_one_the_rule_states(tmp_path: Path) -> None:
    hours = HOURS[:48]
    series = {name: np.zeros(48, dtype=np.float32) for name in era5.HOURLY}
    _write_raw(
        path=tmp_path / "x.download",
        hours=hours,
        series=series,
        lat=52.0,
        lon=5.25,
        units={**era5.HOURLY_UNITS, "ssrd": "W m**-2"},
    )
    with pytest.raises(SystemExit, match="ssrd is in 'W m\\*\\*-2'"):
        era5.read_raw(path=tmp_path / "x.download")


def test_read_raw_refuses_an_archive_that_is_not_one_netcdf(tmp_path: Path) -> None:
    series = {name: np.zeros(48, dtype=np.float32) for name in era5.HOURLY}
    _write_raw(path=tmp_path / "x.download", hours=HOURS[:48], series=series, lat=52.0, lon=5.25, members=2)
    with pytest.raises(SystemExit, match="expected one NetCDF"):
        era5.read_raw(path=tmp_path / "x.download")


def _read_raw_refusal(path: Path, message: str) -> None:
    with pytest.raises(SystemExit, match=message):
        era5.read_raw(path=path)


def test_read_raw_refuses_a_file_that_is_not_a_zip_archive(tmp_path: Path) -> None:
    (tmp_path / "x.download").write_bytes(b"<html>Service unavailable</html>")
    _read_raw_refusal(path=tmp_path / "x.download", message="not a zip archive")


def test_read_raw_refuses_an_archive_with_no_member_or_a_member_besides_the_netcdf(tmp_path: Path) -> None:
    series = {name: np.zeros(48, dtype=np.float32) for name in era5.HOURLY}
    zipfile.ZipFile(tmp_path / "empty.download", "w").close()
    _read_raw_refusal(path=tmp_path / "empty.download", message="expected one NetCDF")
    _write_raw(path=tmp_path / "extra.download", hours=HOURS[:48], series=series, lat=52.0, lon=5.25, extra_member=True)
    _read_raw_refusal(path=tmp_path / "extra.download", message="expected one NetCDF")


def test_read_raw_refuses_a_time_axis_that_is_not_whole_hours_since_1970(tmp_path: Path) -> None:
    series = {name: np.zeros(48, dtype=np.float32) for name in era5.HOURLY}
    _write_raw(
        path=tmp_path / "units.download",
        hours=HOURS[:48],
        series=series,
        lat=52.0,
        lon=5.25,
        time_units="hours since 1900-01-01",
    )
    _read_raw_refusal(path=tmp_path / "units.download", message="not whole hours")
    _write_raw(path=tmp_path / "half.download", hours=HOURS[:48], series=series, lat=52.0, lon=5.25, shift_seconds=1800)
    _read_raw_refusal(path=tmp_path / "half.download", message="not whole hours")


def test_read_raw_refuses_a_netcdf_larger_than_the_ceiling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    series = {name: np.zeros(48, dtype=np.float32) for name in era5.HOURLY}
    _write_raw(path=tmp_path / "x.download", hours=HOURS[:48], series=series, lat=52.0, lon=5.25)
    monkeypatch.setattr(era5, "MAX_NETCDF_BYTES", 1000)
    _read_raw_refusal(path=tmp_path / "x.download", message="larger than 1000 bytes")


def test_iter_tier_gives_the_daily_series_of_the_file_and_a_record_of_it(
    raw_dir: Path, hourly: dict[str, np.ndarray]
) -> None:
    ((name, node, daily, record),) = era5.iter_tier(locations=[("FAKE", 52.1, 5.2)], raw=raw_dir)
    direct = era5.daily_from_hourly(hours=HOURS, lon=5.25, **hourly)
    assert (name, node) == ("FAKE", (52.0, 5.25))
    assert all(np.array_equal(daily[key], direct[key]) for key in era5.DAILY)
    path = raw_dir / "FAKE.download"
    assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert record["size"] == path.stat().st_size
    assert (record["requested_latitude"], record["node_latitude"]) == (52.1, 52.0)


def test_iter_tier_records_the_request_latitude_and_checks_the_node_against_the_cell(
    tmp_path: Path, hourly: dict[str, np.ndarray]
) -> None:
    # The cell was retrieved at -33.26 (REQUEST_LATITUDE); the node must still be the cell centre's.
    _write_raw(path=tmp_path / "-33.25_25.75.download", hours=HOURS, series=hourly, lat=-33.25, lon=25.75)
    ((name, node, _, record),) = era5.iter_tier(locations=[("-33.25:25.75", -33.25, 25.75)], raw=tmp_path)
    assert (name, node) == ("-33.25:25.75", (-33.25, 25.75))
    assert (record["requested_latitude"], record["requested_longitude"]) == (-33.26, 25.75)
    assert (record["node_latitude"], record["node_longitude"]) == (-33.25, 25.75)


@pytest.mark.parametrize(("lat", "lon"), [(53.0, 5.25), (52.13, 5.25), (52.0, 5.38), (52.0, 6.25), (52.0, -5.25)])
def test_iter_tier_refuses_a_node_that_is_not_the_nearest_to_the_request(raw_dir: Path, lat: float, lon: float) -> None:
    with pytest.raises(SystemExit, match="not the nearest"):
        list(era5.iter_tier(locations=[("FAKE", lat, lon)], raw=raw_dir))


@pytest.mark.parametrize(("node_lat", "node_lon"), [(52.1, 5.25), (math.nan, 5.25), (52.0, math.nan), (52.0, math.inf)])
def test_iter_tier_refuses_a_node_that_is_not_on_the_grid(tmp_path: Path, node_lat: float, node_lon: float) -> None:
    series = {name: np.zeros(48, dtype=np.float32) for name in era5.HOURLY}
    _write_raw(path=tmp_path / "OFF.download", hours=HOURS[:48], series=series, lat=node_lat, lon=node_lon)
    with pytest.raises(SystemExit, match="not on the 0.25 degree"):
        list(era5.iter_tier(locations=[("OFF", 52.0, 5.25)], raw=tmp_path))


@pytest.mark.parametrize(("lat", "lon"), [(52.125, 5.25), (51.875, 5.25), (52.0, 5.375), (52.0, 5.125)])
def test_iter_tier_accepts_a_request_half_a_grid_step_from_the_node(raw_dir: Path, lat: float, lon: float) -> None:
    ((_, node, _, _),) = era5.iter_tier(locations=[("FAKE", lat, lon)], raw=raw_dir)
    assert node == (52.0, 5.25)


def test_iter_tier_builds_the_days_from_the_longitude_of_the_node_not_of_the_request(
    tmp_path: Path, hourly: dict[str, np.ndarray]
) -> None:
    # Longitude 7.45 is in the UTC+0 day, the node at 7.5 is in the UTC+1 day: the rule uses the node.
    _write_raw(path=tmp_path / "EDGE.download", hours=HOURS, series=hourly, lat=52.0, lon=7.5)
    ((_, _, daily, _),) = era5.iter_tier(locations=[("EDGE", 52.0, 7.45)], raw=tmp_path)
    at_node = era5.daily_from_hourly(hours=HOURS, lon=7.5, **hourly)
    at_request = era5.daily_from_hourly(hours=HOURS, lon=7.45, **hourly)
    assert not np.array_equal(at_node["tmax"], at_request["tmax"])
    assert all(np.array_equal(daily[name], at_node[name]) for name in era5.DAILY)


@pytest.fixture
def auckland_time(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run in a local time zone far from UTC, so a record that used local time would show it."""
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset is not available on this platform")
    monkeypatch.setenv("TZ", "Pacific/Auckland")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_iter_tier_records_the_modification_time_of_the_file_in_utc(raw_dir: Path, auckland_time: None) -> None:
    path = raw_dir / "FAKE.download"
    os.utime(path, (1_780_000_000, 1_780_000_000))
    ((_, _, _, record),) = era5.iter_tier(locations=[("FAKE", 52.0, 5.25)], raw=raw_dir)
    assert record["retrieved"] == datetime.fromtimestamp(1_780_000_000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert record["retrieved"] == "2026-05-28T20:26:40Z"


def test_iter_tier_names_the_first_location_with_no_file(raw_dir: Path) -> None:
    with pytest.raises(SystemExit, match="1 of 2 locations have no file, the first is ABSENT"):
        list(era5.iter_tier(locations=[("FAKE", 52.0, 5.25), ("ABSENT", 0.0, 0.0)], raw=raw_dir))


def test_prepare_compares_the_digest_with_the_record_and_publishes_the_tier(
    raw_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(era5, "t1b_locations", lambda: [("FAKE", 52.1, 5.2)])
    monkeypatch.setattr(era5, "INPUTS_DIR", tmp_path / "inputs")
    record = tmp_path / "inputs" / "era5_pm" / "t1b" / "provenance.json"
    record.parent.mkdir(parents=True)
    out, sources = tmp_path / "tier.nc", tmp_path / "sources.json"
    args = ["prepare", "--subset", "t1b", "--raw", str(raw_dir)]

    assert era5.main(argv=args) == 0  # no record yet: nothing to compare
    digest = next(line.split()[1] for line in capsys.readouterr().out.splitlines() if line.startswith("content_sha256"))

    record.write_text(json.dumps({"checksum_sha256": "0" * 64}))
    assert era5.main(argv=args + ["--out", str(out)]) == 1
    assert not out.exists(), "a tier that does not match its record is not published"

    record.write_text(json.dumps({"checksum_sha256": digest}))
    assert era5.main(argv=args + ["--out", str(out), "--record", str(sources)]) == 0
    with xr.open_dataset(out, engine="h5netcdf") as tier:
        assert tier["tmax"].dims == ("location", "time")
        assert tier["tmax"].shape == (1, 31045)
        assert str(tier["time"].values[0])[:10] == "1940-01-03"
        assert float(tier["longitude"][0]) == 5.25
    assert (
        json.loads(sources.read_text())["files"]["FAKE"]["sha256"]
        == hashlib.sha256((raw_dir / "FAKE.download").read_bytes()).hexdigest()
    )
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        era5.main(argv=args + ["--out", str(out)])


@pytest.fixture
def fake_t1b(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """One fake T1b location and an empty inputs directory; returns the path of its provenance record."""
    monkeypatch.setattr(era5, "t1b_locations", lambda: [("FAKE", 52.1, 5.2)])
    monkeypatch.setattr(era5, "INPUTS_DIR", tmp_path / "inputs")
    record = tmp_path / "inputs" / "era5_pm" / "t1b" / "provenance.json"
    record.parent.mkdir(parents=True)
    return record


@pytest.fixture(scope="module")
def two_raw(tmp_path_factory: pytest.TempPathFactory, hourly: dict[str, np.ndarray]) -> Path:
    """Two answers with different nodes (one east of Greenwich, one in the south) and different series."""
    directory = tmp_path_factory.mktemp("era5-two")
    _write_raw(path=directory / "A.download", hours=HOURS, series=hourly, lat=52.0, lon=5.25)
    reversed_series = {name: values[::-1].copy() for name, values in hourly.items()}
    _write_raw(path=directory / "B.download", hours=HOURS, series=reversed_series, lat=-33.75, lon=151.25)
    return directory


def test_prepare_digest_and_tier_match_an_independent_build_over_two_locations(
    two_raw: Path,
    hourly: dict[str, np.ndarray],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(era5, "t1b_locations", lambda: [("A", 52.1, 5.2), ("B", -33.8, 151.2)])
    monkeypatch.setattr(era5, "INPUTS_DIR", tmp_path / "inputs")
    reversed_series = {name: values[::-1] for name, values in hourly.items()}
    expected = [
        ((52.0, 5.25), era5.daily_from_hourly(hours=HOURS, lon=5.25, **hourly)),
        ((-33.75, 151.25), era5.daily_from_hourly(hours=HOURS, lon=151.25, **reversed_series)),
    ]
    out = tmp_path / "tier.nc"
    assert era5.main(argv=["prepare", "--subset", "t1b", "--raw", str(two_raw), "--out", str(out)]) == 0
    printed = next(
        line.split()[1] for line in capsys.readouterr().out.splitlines() if line.startswith("content_sha256")
    )
    assert printed == era5.content_digest(entries=expected)
    with xr.open_dataset(out, engine="h5netcdf") as tier:
        assert list(tier["location"].values) == ["A", "B"]
        assert tier["latitude"].values.tolist() == [52.0, -33.75]
        assert tier["longitude"].values.tolist() == [5.25, 151.25]
        assert (str(tier["time"].values[0])[:10], str(tier["time"].values[-1])[:10]) == ("1940-01-03", "2024-12-31")
        for index, (_, daily) in enumerate(expected):
            for name in era5.DAILY:
                assert np.array_equal(tier[name].isel(location=index).values, daily[name]), (index, name)


def test_prepare_refuses_the_same_path_for_both_outputs_before_writing_either(
    raw_dir: Path, tmp_path: Path, fake_t1b: Path
) -> None:
    same = tmp_path / "both.json"
    with pytest.raises(SystemExit, match="same path"):
        era5.main(argv=["prepare", "--subset", "t1b", "--raw", str(raw_dir), "--out", str(same), "--record", str(same)])
    assert not same.exists()


def test_prepare_after_a_digest_mismatch_writes_the_record_of_the_files_but_not_the_tier(
    raw_dir: Path, tmp_path: Path, fake_t1b: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_t1b.write_text(json.dumps({"checksum_sha256": "0" * 64}))
    out, sources = tmp_path / "tier.nc", tmp_path / "sources.json"
    arguments = ["prepare", "--subset", "t1b", "--raw", str(raw_dir), "--out", str(out), "--record", str(sources)]
    assert era5.main(argv=arguments) == 1
    printed = next(
        line.split()[1] for line in capsys.readouterr().out.splitlines() if line.startswith("content_sha256")
    )
    assert not out.exists()
    record = json.loads(sources.read_text())
    assert record["content_sha256"] == printed != "0" * 64
    assert record["files"]["FAKE"]["sha256"] == hashlib.sha256((raw_dir / "FAKE.download").read_bytes()).hexdigest()


def test_prepare_refuses_a_record_path_that_exists(raw_dir: Path, tmp_path: Path, fake_t1b: Path) -> None:
    sources = tmp_path / "sources.json"
    sources.write_text("kept")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        era5.main(argv=["prepare", "--subset", "t1b", "--raw", str(raw_dir), "--record", str(sources)])
    assert sources.read_text() == "kept"


class _FakeCds:
    """A stand-in for the ``cdsapi`` module: writes the target, records the requests, can fail one location."""

    def __init__(self, fail_longitude: float | None = None) -> None:
        self.requests: list[dict[str, object]] = []
        self.fail_longitude = fail_longitude

    def Client(self, *, progress: bool) -> _FakeCds:  # noqa: N802 - the name of the real class
        assert progress is False, "each worker runs without its own progress bar"
        return self

    def retrieve(self, name: str, request: dict[str, object], target: str) -> None:
        assert name == era5.DATASET
        self.requests.append(request)
        if request["location"]["longitude"] == self.fail_longitude:  # type: ignore[index]
            raise RuntimeError("429 Too Many Requests")
        Path(target).write_bytes(b"zip")


def test_fetch_requests_each_missing_location_once_and_keeps_what_it_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeCds()
    monkeypatch.setitem(sys.modules, "cdsapi", fake)
    (tmp_path / "A.download").write_bytes(b"already here")
    places = [("A", 1.0, 2.0), ("B", 3.0, 4.0), ("27.75:37.75", 27.75, 37.75), ("D", 5.0, 6.0)]
    assert era5.fetch(locations=places, out=tmp_path) == 0
    assert [request["location"]["longitude"] for request in fake.requests] == [4.0, 37.75, 6.0]  # type: ignore[index]
    assert (tmp_path / "A.download").read_bytes() == b"already here"
    assert (tmp_path / "27.75_37.75.download").read_bytes() == b"zip"
    assert not list(tmp_path.glob("*.part"))


def test_fetch_only_requests_the_one_named_location(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeCds()
    monkeypatch.setitem(sys.modules, "cdsapi", fake)
    arguments = ["fetch", "--subset", "t1b", "--out", str(tmp_path), "--only", "KNMI260"]
    assert era5.main(argv=arguments) == 0
    assert fake.requests == [era5.request(lat=52.10, lon=5.18)]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["KNMI260.download"]


def test_fetch_requests_the_refused_cell_at_its_recorded_latitude(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeCds()
    monkeypatch.setitem(sys.modules, "cdsapi", fake)
    assert era5.fetch(locations=[("-33.25:25.75", -33.25, 25.75)], out=tmp_path) == 0
    assert fake.requests == [era5.request(lat=-33.26, lon=25.75)]
    assert (tmp_path / "-33.25_25.75.download").exists()


def test_fetch_stops_at_the_first_failure_and_names_the_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeCds(fail_longitude=4.0)
    monkeypatch.setitem(sys.modules, "cdsapi", fake)
    with pytest.raises(SystemExit, match="B: 429 Too Many Requests"):
        era5.fetch(locations=[("A", 1.0, 2.0), ("B", 3.0, 4.0), ("C", 5.0, 6.0)], out=tmp_path)
    assert [request["location"]["longitude"] for request in fake.requests] == [2.0, 4.0]  # type: ignore[index]
    assert (tmp_path / "A.download").exists()
    assert not (tmp_path / "B.download").exists()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[]", "no valid tier checksum"),
        ('{"checksum_sha256": 0}', "no valid tier checksum"),
        ('{"checksum_sha256": "short"}', "no valid tier checksum"),
        ("{", "cannot read the record"),
    ],
)
def test_prepare_refuses_a_record_without_a_valid_tier_checksum(
    raw_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str, message: str
) -> None:
    monkeypatch.setattr(era5, "t1b_locations", lambda: [("FAKE", 52.1, 5.2)])
    monkeypatch.setattr(era5, "INPUTS_DIR", tmp_path / "inputs")
    record = tmp_path / "inputs" / "era5_pm" / "t1b" / "provenance.json"
    record.parent.mkdir(parents=True)
    record.write_text(text)
    with pytest.raises(SystemExit, match=message):
        era5.main(argv=["prepare", "--subset", "t1b", "--raw", str(raw_dir)])


RECORDS = ROOT / "intercomparison" / "inputs" / "era5_pm"
T1B_RECORDS = RECORDS / "t1b"
T3_RECORDS = RECORDS / "t3"
RAW_SIZE = 23_896_568  # bytes of every retrieved answer, as inputs.md states
DOC_DIGEST_PATTERNS = {
    "t1b": r"\*\*Acquired\.\*\* `T1b/era5-pm`.*?tier content digest is `([0-9a-f]{64})`",
    "t3": r"\*\*Acquired, `T3/era5-pm`\.\*\*.*?tier content digest is `([0-9a-f]{64})`",
}


def _era5_section() -> str:
    return INPUTS_DOC.read_text(encoding="utf-8").partition("## ERA5 meteorology")[2]


def _digest_in_the_doc(subset: str) -> str:
    """The tier content digest in the Acquired paragraph of one subset."""
    found = re.search(DOC_DIGEST_PATTERNS[subset], _era5_section(), flags=re.DOTALL)
    assert found, f"no Acquired paragraph with a tier content digest for {subset}"
    return found.group(1)


def _validate_provenance(provenance: dict[str, object]) -> None:
    schema = json.loads((ROOT / "tests" / "fixture" / "provenance_schema.json").read_text())
    jsonschema.validate(provenance, schema)
    assert provenance["doi"] == "10.24381/1cf1ad76"


def test_t1b_era5_provenance_validates_and_its_digest_is_in_the_inputs_doc() -> None:
    provenance = json.loads((T1B_RECORDS / "provenance.json").read_text(encoding="utf-8"))
    _validate_provenance(provenance=provenance)
    assert provenance["checksum_sha256"] == _digest_in_the_doc(subset="t1b")


def test_t1b_era5_sources_record_each_station_with_a_node_beside_the_request() -> None:
    sources = json.loads((T1B_RECORDS / "sources.json").read_text(encoding="utf-8"))
    provenance = json.loads((T1B_RECORDS / "provenance.json").read_text(encoding="utf-8"))
    stations = era5.t1b_locations()
    assert list(sources["files"]) == [name for name, _, _ in stations]
    assert sources["request"]["date"] == era5.REQUEST_DATES
    assert sources["request"]["variable"] == list(era5.VARIABLES)
    assert f"{RAW_SIZE:,}" in _era5_section()
    for name, lat, lon in stations:
        record = sources["files"][name]
        assert (record["requested_latitude"], record["requested_longitude"]) == (lat, lon)
        assert abs(record["node_latitude"] - lat) <= era5.NODE_SPACING / 2
        assert abs(record["node_longitude"] - lon) <= era5.NODE_SPACING / 2
        assert record["node_latitude"] % era5.NODE_SPACING == 0, name
        assert record["node_longitude"] % era5.NODE_SPACING == 0, name
        assert record["size"] == RAW_SIZE, name
        assert re.fullmatch(r"[0-9a-f]{64}", record["sha256"]), name
        assert f"`{record['sha256']}`" in _era5_section(), name  # the doc's raw SHA-256 table
        assert record["retrieved"].startswith("2026-12-10T"), name
    assert len({record["sha256"] for record in sources["files"].values()}) == len(stations)
    assert provenance["download_date"] == max(record["retrieved"] for record in sources["files"].values())[:10]


def test_t3_era5_provenance_validates_and_its_digest_is_in_the_inputs_doc() -> None:
    provenance = json.loads((T3_RECORDS / "provenance.json").read_text(encoding="utf-8"))
    _validate_provenance(provenance=provenance)
    assert provenance["checksum_sha256"] == _digest_in_the_doc(subset="t3")
    assert provenance["checksum_sha256"] != _digest_in_the_doc(subset="t1b")


def test_t3_era5_sources_hash_every_cell_and_the_cells_are_era5_nodes() -> None:
    sources = json.loads((T3_RECORDS / "sources.json").read_text(encoding="utf-8"))
    provenance = json.loads((T3_RECORDS / "provenance.json").read_text(encoding="utf-8"))
    cells = era5.t3_locations()
    assert list(sources["sha256"]) == [name for name, _, _ in cells]
    assert all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in sources["sha256"].values())
    assert len(set(sources["sha256"].values())) == len(cells) == 1000, "each cell has its own file"
    assert sources["size"] == RAW_SIZE
    assert sources["request"]["date"] == era5.REQUEST_DATES
    assert sources["request"]["variable"] == list(era5.VARIABLES)
    for name, lat, lon in cells:  # a node is a multiple of the grid spacing, so the request is the node
        assert lat % era5.NODE_SPACING == 0, name
        assert lon % era5.NODE_SPACING == 0, name
    assert sources["retrieved"]["first"] <= sources["retrieved"]["last"]
    assert provenance["download_date"] == sources["retrieved"]["last"][:10]
    # The one cell that was retrieved with a request off its centre says so, and no other cell does.
    assert set(sources["deviations"]) == {"-33.25:25.75"}
    assert set(sources["deviations"]) == set(era5.REQUEST_LATITUDE), "each deviation is applied by the code"
    assert "-33.26" in sources["deviations"]["-33.25:25.75"]
    assert "-33.26" in provenance["notes"]


def test_no_era5_tier_or_raw_file_is_committed() -> None:
    inputs = ROOT / "intercomparison" / "inputs"
    committed = [path for pattern in ("*.nc", "*.zip", "*.download") for path in inputs.rglob(pattern)]
    assert not committed
