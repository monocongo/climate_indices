"""Tests for the T1b long station record tooling (issue #1718)."""

from __future__ import annotations

import calendar
import errno
import importlib.util
import io
import json
import re
import sys
import tarfile
import zipfile
from pathlib import Path
from types import ModuleType
from typing import IO, Any, cast

import jsonschema
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = ROOT / "intercomparison" / "t1b_stations.py"
    spec = importlib.util.spec_from_file_location("t1b_stations", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["t1b_stations"] = module
    spec.loader.exec_module(module)
    return module


t1b = _load()


def _dly_line(
    station: str, year: int, month: int, element: str, days: dict[int, tuple[int, str, str]], fill: int
) -> str:
    """One fixed-width .dly record; ``days`` overrides (value, mflag, qflag) per day, other real days are ``fill``."""
    length = calendar.monthrange(year, month)[1]
    cells = []
    for day in range(1, 32):
        value, mflag, qflag = days.get(day, (fill if day <= length else -9999, " ", " "))
        source = " " if value == -9999 else "S"
        cells.append(f"{value:5d}{mflag}{qflag}{source}")
    return f"{station}{year:4d}{month:02d}{element}" + "".join(cells)


def _month(
    year: int = 2000,
    month: int = 2,
    prcp: dict[int, tuple[int, str, str]] | None = None,
    tmax: dict[int, tuple[int, str, str]] | None = None,
    tmin: dict[int, tuple[int, str, str]] | None = None,
) -> bytes:
    lines = [
        _dly_line("XX000000001", year, month, element, days or {}, fill)
        for element, days, fill in (("PRCP", prcp, 10), ("TMAX", tmax, 200), ("TMIN", tmin, 100))
    ]
    return ("\n".join(lines) + "\n").encode()


MISS = (-9999, " ", " ")


def test_leap_february_sums_and_means() -> None:
    series = t1b.monthly(*t1b.parse_dly(_month()))
    assert series.month.tolist() == [2000 * 12 + 1]
    assert series.prcp_tenths.tolist() == [290]  # 29 days of 1.0 mm
    assert series.tmax.tolist() == [20.0]
    assert series.tmin.tolist() == [10.0]
    assert series.tmean.tolist() == [15.0]


@pytest.mark.parametrize("cell", [MISS, (500, " ", "I"), (0, "P", " ")])
def test_one_missing_precipitation_day_invalidates_the_month(cell: tuple[int, str, str]) -> None:
    assert t1b.monthly(*t1b.parse_dly(_month(prcp={5: cell}))).month.size == 0


def test_trace_counts_as_zero_precipitation() -> None:
    series = t1b.monthly(*t1b.parse_dly(_month(prcp={5: (0, "T", " ")})))
    assert series.prcp_tenths.tolist() == [280]


@pytest.mark.parametrize("mflag", ["P", "T"])
def test_precipitation_measurement_flags_do_not_apply_to_temperature(mflag: str) -> None:
    series = t1b.monthly(*t1b.parse_dly(_month(tmax={5: (900, mflag, " ")})))
    assert series.tmax.tolist() == [6500 / 290]


@pytest.mark.parametrize("element", ["tmax", "tmin"])
@pytest.mark.parametrize(("missing", "valid"), [(3, 1), (4, 0)])
def test_temperature_day_allowance(element: str, missing: int, valid: int) -> None:
    days = dict.fromkeys(range(1, missing + 1), (900, " ", "X"))  # flagged values must not enter the mean
    series = t1b.monthly(*t1b.parse_dly(_month(**{element: days})))
    assert series.month.size == valid
    if valid:
        assert getattr(series, element).tolist() == [20.0 if element == "tmax" else 10.0]


def test_day_slots_beyond_the_month_length_are_ignored() -> None:
    series = t1b.monthly(*t1b.parse_dly(_month(year=2001, prcp={29: (999, " ", " ")})))
    assert series.prcp_tenths.tolist() == [280]


def test_a_missing_element_record_invalidates_the_month() -> None:
    two_records = b"\n".join(_month().split(b"\n")[:2])
    assert t1b.monthly(*t1b.parse_dly(two_records)).month.size == 0


def test_data_after_december_2024_are_dropped() -> None:
    text = _month(year=2024, month=12) + _month(year=2025, month=1)
    assert t1b.monthly(*t1b.parse_dly(text)).month.tolist() == [2024 * 12 + 11]


def test_duplicate_record_is_rejected() -> None:
    data = _month() + _month()
    with pytest.raises(SystemExit, match="duplicate"):
        t1b.parse_dly(data)


@pytest.mark.parametrize("stamp", [b"20XX02", b"200000", b"200013"])
def test_invalid_dly_month_is_rejected(stamp: bytes) -> None:
    data = _month().replace(b"200002", stamp, 1)
    with pytest.raises(SystemExit, match=r"XX000000001: invalid \.dly date on line 1"):
        t1b.parse_dly(data)


def _series(first_year: int, last_year: int, precip_mm: list[float] | float = 100.0, drop: tuple[int, ...] = ()):
    index = np.arange(first_year * 12, last_year * 12 + 12)
    index = index[~np.isin(index, drop)]
    monthly = np.broadcast_to(np.asarray(precip_mm, dtype=float), (12,))
    tenths = np.rint(monthly[index % 12] * 10).astype(np.int64)
    temps = np.full(index.size, 10.0)
    return t1b.Series(index, tenths, temps, temps, temps)


def test_span_boundary_counts_both_ends() -> None:
    full = _series(1941, 2020)
    assert t1b.eligible(full, 960)
    assert not t1b.eligible(_series(1941, 2020, drop=(1941 * 12,)), 960)


def test_valid_fraction_boundary() -> None:
    gaps = tuple(range(1945 * 12, 1945 * 12 + 48))  # 48 of 960 months: exactly 95% valid
    assert t1b.eligible(_series(1941, 2020, drop=gaps), 960)
    assert not t1b.eligible(_series(1941, 2020, drop=(*gaps, 1950 * 12)), 960)


def test_calendar_month_needs_27_valid_years_in_normals() -> None:
    januaries = tuple(year * 12 for year in (1995, 1996, 1997))
    assert t1b.eligible(_series(1900, 2020, drop=januaries), 960)
    assert not t1b.eligible(_series(1900, 2020, drop=(*januaries, 1998 * 12)), 960)


def test_class_boundaries_and_hemisphere() -> None:
    dry = [0.0] * 3 + [27.7] * 9  # 249.3 mm, exactly 25% zero months
    assert t1b.classify(_series(1991, 2020, dry), 70.0) == "arid, zero-heavy"
    northern = [0, 0, 0, 80, 80, 80, 80, 40, 40, 25, 25, 50]  # 500 mm, 80% April-September
    assert t1b.classify(_series(1991, 2020, northern), 0.0) == "monsoonal"
    assert t1b.classify(_series(1991, 2020, northern), -0.1) is None
    southern = northern[6:] + northern[:6]
    assert t1b.classify(_series(1991, 2020, southern), -10.0) == "monsoonal"
    humid = [50.0] * 11 + [450.0]  # exactly 1000 mm, driest month exactly 50 mm
    assert t1b.classify(_series(1991, 2020, humid), 65.0) == "humid"
    assert t1b.classify(_series(1991, 2020, 30.0), -60.0) == "high latitude"
    assert t1b.classify(_series(1991, 2020, 30.0), 59.9) is None


@pytest.mark.parametrize(
    "monthly",
    [
        [0.0] * 3 + [27.8] * 7 + [27.7] * 2,  # exactly 250 mm: not arid
        [0.0] * 2 + [24.0] * 10,  # under 250 mm, under 25% zero months
        [49.9] * 11 + [451.1],  # 1000 mm, driest month under 50 mm
        [50.0] * 11 + [449.9],  # under 1000 mm
        [0, 0, 0, 80, 80, 80, 80, 40, 40, 25, 25, 49.9],  # under 500 mm
        [0, 0, 0, 80, 80, 80, 80, 40, 39.9, 25, 25, 50.1],  # under 80% in the warm half-year
    ],
)
def test_just_outside_a_class_threshold(monthly: list[float]) -> None:
    assert t1b.classify(_series(1991, 2020, monthly), 10.0) is None


def test_monsoonal_precedes_humid() -> None:
    both = [50.0] * 3 + [200.0] * 6 + [50.0] * 3
    assert t1b.classify(_series(1991, 2020, both), 10.0) == "monsoonal"


def test_a_calendar_month_absent_from_the_normals_gives_no_class() -> None:
    januaries = tuple(year * 12 for year in range(1991, 2021))
    assert t1b.classify(_series(1991, 2020, drop=januaries), 10.0) is None


def test_years_after_2020_stay_out_of_the_normals() -> None:
    series = _series(1991, 2024, 30.0)
    series.prcp_tenths[series.month >= 2021 * 12] = 10_000
    assert t1b.classify(series, 10.0) is None
    januaries = tuple(year * 12 for year in (1995, 1996, 1997, 1998))
    assert not t1b.eligible(_series(1900, 2024, drop=januaries), 960)


def test_classification_ignores_months_outside_1991_2020() -> None:
    series = _series(1941, 2020, 100.0)
    series.prcp_tenths[series.month < 1991 * 12] = 0
    assert t1b.classify(series, 10.0) == "humid"


def _station(station: str, cls: str | None, first: int, last: int = 2020, drop: tuple[int, ...] = ()):
    series = _series(first, last, drop=drop)
    return t1b.Candidate(station, cls, t1b.record_stats(series))


def test_pick_most_months_then_lowest_id_with_per_class_span_fallback() -> None:
    picks = t1b.pick(
        [
            _station("B", "humid", 1900),
            _station("A", "humid", 1900),
            _station("C", "humid", 1920),
            _station("0", "humid", 1899, drop=tuple(range(1950 * 12, 1952 * 12))),  # longer span, fewer months
            _station("D", "arid, zero-heavy", 1971),  # 600 months: only the 480 rung
            _station("E", "monsoonal", 1956),  # 780 months: the 720 rung
            _station("F", "monsoonal", 1976),
        ]
    )
    assert {p["class"]: (p["id"], p["span_used"]) for p in picks} == {
        "arid, zero-heavy": ("D", 480),
        "monsoonal": ("E", 720),
        "humid": ("A", 960),
        "high latitude": (None, None),
    }
    assert [p["class"] for p in picks] == list(t1b.CLASSES)


def test_prefilter_boundaries(tmp_path: Path) -> None:
    def rows(station: str, first: int, last: int) -> str:
        return "".join(f"{station} {0.0:8.4f} {0.0:9.4f} {e} {first} {last}\n" for e in ("PRCP", "TMAX", "TMIN"))

    inventory = tmp_path / "inventory.txt"
    inventory.write_text(
        rows("XX000000001", 1900, 2017)  # exactly 27 normal years
        + rows("XX000000002", 1900, 2016)  # 26
        + rows("XX000000003", 1985, 2033)  # exactly 480 common months through 2024
        + rows("XX000000004", 1986, 2033)  # 468
    )
    assert t1b.prefilter(inventory) == {"XX000000001", "XX000000003"}


def test_malformed_inventory_year_is_rejected(tmp_path: Path) -> None:
    inventory = tmp_path / "inventory.txt"
    inventory.write_text(f"XX000000001 {0.0:8.4f} {0.0:9.4f} PRCP xxxx 2024\n")
    with pytest.raises(SystemExit, match="inventory.txt: malformed inventory on line 1"):
        t1b.prefilter(inventory)


def _knmi(days: list[tuple[int, str, str, str]]) -> bytes:
    rows = ["BRON: KNMI", "# STN,YYYYMMDD,   TN,   TX,   RH"]
    rows += [f"  260,{date},{tn:>5},{tx:>5},{rh:>5}" for date, tn, tx, rh in days]
    return ("\r\n".join(rows) + "\r\n").encode()


def test_knmi_trace_blank_and_month_rule() -> None:
    january = [(20000100 + d, "10", "50", "20") for d in range(1, 32)]
    january[0] = (20000101, "", "50", "-1")  # trace, one blank TN
    february = [(20000200 + d, "10", "50", "20") for d in range(1, 30)]
    february[0] = (20000201, "10", "50", "")
    series = t1b.monthly(*t1b.parse_knmi(_knmi(january + february)))
    assert series.month.tolist() == [2000 * 12]
    assert series.prcp_tenths.tolist() == [600]
    assert series.tmin.tolist() == [1.0]


def test_knmi_data_after_december_2024_are_dropped() -> None:
    index, _ = t1b.parse_knmi(
        _knmi([(20241231, "10", "50", "20"), (20250101, "x", "50", "20")])
    )  # a dropped row is not parsed
    assert index.tolist() == [2024 * 12 + 11]


@pytest.mark.parametrize("stamp", [20000100, 20000132, 20000230, 20001301])
def test_invalid_knmi_date_is_rejected(stamp: int) -> None:
    data = _knmi([(stamp, "10", "50", "20")])
    with pytest.raises(SystemExit, match="KNMI file: malformed row on line 3"):
        t1b.parse_knmi(data)


def test_knmi_bytes_reads_the_zip_member_or_exits(tmp_path: Path) -> None:
    for name, member in (("good.zip", "etmgeg_260.txt"), ("bad.zip", "other.txt")):
        with zipfile.ZipFile(tmp_path / name, "w") as archive:
            archive.writestr(member, b"data")
    assert t1b._knmi_bytes(tmp_path / "good.zip") == b"data"
    with pytest.raises(SystemExit, match="no etmgeg_260"):
        t1b._knmi_bytes(tmp_path / "bad.zip")


def test_unusable_inputs_exit_with_a_message() -> None:
    short_row = _knmi([]) + b"  260,20000101\r\n"
    with pytest.raises(SystemExit, match="malformed row on line 3"):
        t1b.parse_knmi(short_row)
    empty = _series(2000, 2000, drop=tuple(range(2000 * 12, 2001 * 12)))
    with pytest.raises(SystemExit, match="no valid month"):
        t1b.to_csv(empty)


def test_csv_keeps_gaps_as_empty_fields() -> None:
    base = _series(2000, 2000, drop=(2000 * 12 + 1,))
    series = base._replace(tmax=base.tmax + 10, tmean=base.tmean + 5)
    lines = t1b.to_csv(series).splitlines()
    assert lines[0] == "month,precip_mm,tmin_c,tmax_c,tmean_c"
    assert lines[1] == "2000-01,100.0,10.0,20.0,15.0"
    assert lines[2] == "2000-02,,,,"
    assert len(lines) == 13


def _tarball(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(f"ghcnd_all/{name}.dly")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


@pytest.mark.parametrize("as_directory", [False, True])
def test_dly_files_reads_a_tarball_or_directory(tmp_path: Path, as_directory: bool) -> None:
    if as_directory:
        source = tmp_path
        (tmp_path / "AA.dly").write_bytes(b"a")
        (tmp_path / "BB.dly").write_bytes(b"b")
    else:
        source = _tarball(tmp_path / "all.tar.gz", {"AA": b"a", "BB": b"b"})
    assert dict(t1b.dly_files(source, {"BB"})) == {"BB": b"b"}
    with pytest.raises(SystemExit, match="CC"):
        dict(t1b.dly_files(source, {"BB", "CC"}))


def _long_record(station: str, first: int) -> bytes:
    lines = [
        _dly_line(station, year, month, element, {}, fill)
        for year in range(first, 2025)
        for month in range(1, 13)
        for element, fill in (("PRCP", 40), ("TMAX", 200), ("TMIN", 100))
    ]
    return ("\n".join(lines) + "\n").encode()


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """One humid station (4.0 mm/day), De Bilt listed under its WMO ID, and a short KNMI file."""
    records = tmp_path / "records"
    records.mkdir()
    ids = ("XX000000001", "NLM00006260")
    for station in ids:
        (records / f"{station}.dly").write_bytes(_long_record(station, 1930))
    stations = tmp_path / "stations.txt"
    stations.write_text(
        f"{ids[0]} {10.0:8.4f} {20.0:9.4f} {5.0:6.1f}    {'TEST':30} {'':3} {'':3} {'':5}\n"
        f"{ids[1]} {52.1:8.4f} {5.18:9.4f} {2.0:6.1f}    {'DE BILT':30} {'':3} {'':3} 06260\n"
    )
    inventory = tmp_path / "inventory.txt"
    inventory.write_text(
        "".join(f"{s} {0.0:8.4f} {0.0:9.4f} {e} 1930 2024\n" for s in ids for e in ("PRCP", "TMAX", "TMIN"))
    )
    knmi = tmp_path / "etmgeg_260.txt"
    knmi.write_bytes(_knmi([(20000100 + d, "10", "50", "20") for d in range(1, 32)]))
    monkeypatch.setattr(t1b, "SELECTION_PATH", tmp_path / "selection.json")
    monkeypatch.setattr(t1b, "PROVENANCE_PATH", tmp_path / "provenance.json")
    return {"records": records, "stations": stations, "inventory": inventory, "knmi": knmi, "root": tmp_path}


def _select(ws: dict[str, Path]) -> int:
    return t1b.main(
        [
            "select",
            "--stations",
            str(ws["stations"]),
            "--inventory",
            str(ws["inventory"]),
            "--ghcnd",
            str(ws["records"]),
        ]
    )


def test_select_excludes_de_bilt_and_never_reselects(workspace: dict[str, Path]) -> None:
    assert _select(workspace) == 0
    selection = json.loads(t1b.SELECTION_PATH.read_text())
    humid = next(p for p in selection["classes"] if p["class"] == "humid")
    assert (humid["id"], humid["span_used"], humid["eligible_stations"]) == ("XX000000001", 960, 1)
    assert selection["candidates_read"] == 1
    assert selection["anchor"]["id"] == "KNMI260"
    with pytest.raises(SystemExit, match="already"):
        _select(workspace)


def test_select_leaves_no_file_behind_when_publishing_fails(
    workspace: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(*_: object) -> None:
        raise OSError(errno.ENOSPC, "no space left")

    before = set(workspace["root"].iterdir())
    with monkeypatch.context() as patch:
        patch.setattr(t1b.os, "link", full)
        with pytest.raises(SystemExit, match="no space"):
            _select(workspace)
    assert set(workspace["root"].iterdir()) == before
    assert _select(workspace) == 0


def test_select_names_an_inventory_station_that_is_not_listed(workspace: dict[str, Path]) -> None:
    workspace["stations"].write_text("")
    with pytest.raises(SystemExit, match="not listed"):
        _select(workspace)


def test_station_list_accepts_lowercase_hyphens_and_underscores(workspace: dict[str, Path]) -> None:
    path = workspace["stations"]
    path.write_text(path.read_text().replace("XX000000001", "XX00a_-0001"))
    assert "XX00a_-0001" in t1b.station_list(path)


@pytest.mark.parametrize(("start", "problem"), [(0, "invalid station ID"), (12, "malformed station")])
def test_select_rejects_malformed_station_metadata(workspace: dict[str, Path], start: int, problem: str) -> None:
    text = workspace["stations"].read_text()
    workspace["stations"].write_text(text[:start] + "?" + text[start + 1 :])
    with pytest.raises(SystemExit, match=rf"stations.txt: {problem} on line 1"):
        _select(workspace)
    assert not t1b.SELECTION_PATH.exists()


def test_prepare_checks_its_paths_before_reading_the_data(workspace: dict[str, Path]) -> None:
    _select(workspace)
    argv = ["prepare", "--ghcnd", "absent", "--knmi", "absent"]
    missing = str(workspace["root"] / "no" / "series")
    with pytest.raises(SystemExit, match="not a writable directory"):
        t1b.main([*argv, "--out", missing])
    with pytest.raises(SystemExit, match="tier checksum"):
        t1b.main(argv)


@pytest.mark.parametrize("selection", [[], {"classes": [{}]}, {"classes": [{"id": "short"}]}])
def test_prepare_rejects_an_invalid_selection_before_reading_data(
    selection: object, workspace: dict[str, Path]
) -> None:
    t1b.SELECTION_PATH.write_text(json.dumps(selection))
    t1b.PROVENANCE_PATH.write_text(json.dumps({"checksum_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="selection.json"):
        t1b.main(["prepare", "--ghcnd", "absent", "--knmi", "absent"])


@pytest.mark.parametrize("provenance", [[], {"checksum_sha256": 0}, {"checksum_sha256": "short"}])
def test_prepare_rejects_an_invalid_checksum_before_reading_data(
    provenance: object, workspace: dict[str, Path]
) -> None:
    t1b.SELECTION_PATH.write_text(json.dumps({"classes": []}))
    t1b.PROVENANCE_PATH.write_text(json.dumps(provenance))
    with pytest.raises(SystemExit, match="tier checksum"):
        t1b.main(["prepare", "--ghcnd", "absent", "--knmi", "absent"])


def test_prepare_publishes_only_a_matching_digest(workspace: dict[str, Path]) -> None:
    _select(workspace)
    out = workspace["root"] / "series"
    argv = ["prepare", "--ghcnd", str(workspace["records"]), "--knmi", str(workspace["knmi"]), "--out", str(out)]
    files = t1b.build(workspace["records"], workspace["knmi"], json.loads(t1b.SELECTION_PATH.read_text()))
    assert sorted(files) == ["KNMI260.csv", "XX000000001.csv"]
    t1b.PROVENANCE_PATH.write_text(json.dumps({"checksum_sha256": "0" * 64}))
    assert t1b.main(argv) == 1
    assert not out.exists()
    t1b.PROVENANCE_PATH.write_text(json.dumps({"checksum_sha256": t1b.listing_digest(files)}))
    assert t1b.main(argv) == 0
    assert (out / "XX000000001.csv").read_text() == files["XX000000001.csv"]
    with pytest.raises(SystemExit, match="refusing"):
        t1b.main(argv)


@pytest.mark.parametrize("occupied", [False, True])
def test_prepare_preserves_an_occupied_destination_and_rolls_back_failed_publication(
    workspace: dict[str, Path], monkeypatch: pytest.MonkeyPatch, occupied: bool
) -> None:
    out = workspace["root"] / "series"
    files = {"first.csv": "first\n", "second.csv": "second\n"}
    digest = t1b.listing_digest(files)
    t1b.SELECTION_PATH.write_text(json.dumps({"classes": []}))
    t1b.PROVENANCE_PATH.write_text(json.dumps({"checksum_sha256": digest}))

    def build(*_: object) -> dict[str, str]:
        if occupied:
            out.mkdir()
        return files

    original_open = Path.open

    def open_path(path: Path, *args: Any, **kwargs: Any) -> IO[Any]:
        if path == out / "second.csv":
            raise OSError(errno.ENOSPC, "no space left")
        return cast(IO[Any], original_open(path, *args, **kwargs))

    monkeypatch.setattr(t1b, "build", build)
    if not occupied:
        monkeypatch.setattr(Path, "open", open_path)
    with pytest.raises(SystemExit, match="refusing" if occupied else "no space"):
        t1b.main(["prepare", "--ghcnd", "unused", "--knmi", "unused", "--out", str(out)])
    if occupied:
        assert list(out.iterdir()) == []
    else:
        assert not out.exists()


def test_t1b_records_validate_and_agree_with_the_committed_series_and_inputs_doc() -> None:
    directory = ROOT / "intercomparison" / "inputs" / "t1b"
    provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
    jsonschema.validate(provenance, json.loads((ROOT / "tests" / "fixture" / "provenance_schema.json").read_text()))
    sources = json.loads((directory / "sources.json").read_text(encoding="utf-8"))
    for name, entry in sources["files"].items():
        assert re.fullmatch(r"[a-f0-9]{64}", entry["sha256"]), name
        assert entry["size"] > 0, name
    doc = (ROOT / "docs" / "research" / "reference-papers" / "inputs.md").read_text(encoding="utf-8")
    assert sources["ghcn_daily_version"] in doc
    assert provenance["checksum_sha256"] in doc

    selection = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    series = {path.name: path.read_bytes().decode() for path in (directory / "series").glob("*.csv")}
    assert t1b.ANCHOR_FILE == f"{selection['anchor']['id']}.csv"
    assert set(series) == {t1b.ANCHOR_FILE} | {f"{entry['id']}.csv" for entry in selection["classes"]}
    assert t1b.listing_digest(series) == provenance["checksum_sha256"]
    lines = doc.splitlines()
    eligible = {f"{e['id']}": str(e["eligible_stations"]) for e in selection["classes"]}
    eligible["KNMI260"] = "not in a class"
    for name, text in series.items():
        cells = [line.split(",") for line in text.splitlines()[1:]]
        for row in (row for row in cells if row[1]):
            tmin, tmax, tmean = (float(value) for value in row[2:])
            assert tmin <= tmax, (name, row[0])
            assert tmean == (tmax + tmin) / 2, (name, row[0])
        assert cells[-1][0] <= "2024-12", name
        station = name.removesuffix(".csv")
        count = sum(bool(row[1]) for row in cells)
        expected = f"{cells[0][0]} to {cells[-1][0]} | {count:,} | {eligible[station]} |"
        assert any(f"`{station}`" in line and expected in line for line in lines), (name, expected)
    for entry in selection["classes"]:
        rows = [line.split(",") for line in series[f"{entry['id']}.csv"].splitlines()[1:]]
        valid = [row for row in rows if row[1]]
        assert (len(rows), len(valid)) == (entry["span_months"], entry["valid_months"])
        month = np.array([int(row[0][:4]) * 12 + int(row[0][5:]) - 1 for row in valid])
        tenths = np.array([round(float(row[1]) * 10) for row in valid])
        empty = np.zeros(len(valid))
        records = t1b.Series(month, tenths, empty, empty, empty)
        assert t1b.classify(records, entry["latitude"]) == entry["class"]
        assert entry["span_used"] == next(span for span in t1b.SPANS if t1b.eligible(records, span))


def test_listing_digest_matches_shasum_listing() -> None:
    import hashlib

    files = {"b.csv": "2\n", "B.csv": "1\n"}
    listing = "".join(f"{hashlib.sha256(files[n].encode()).hexdigest()}  {n}\n" for n in ("B.csv", "b.csv"))
    assert t1b.listing_digest(files) == hashlib.sha256(listing.encode()).hexdigest()
