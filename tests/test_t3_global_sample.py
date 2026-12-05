"""Tests for the T3 global CRU TS sample tooling (issue #1720)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import jsonschema
import numpy as np
import pandas as pd
import pytest
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
T3_DIR = ROOT / "intercomparison" / "inputs" / "t3"
INPUTS_DOC = ROOT / "docs" / "research" / "reference-papers" / "inputs.md"

# CRU TS stamps each month near its middle.
TIMES = pd.date_range("1901-01-01", "2024-12-01", freq="MS") + pd.Timedelta(days=15)
IN_WINDOW = (TIMES.year >= 1981) & (TIMES.year <= 2010)
WINDOW_DAYS = 10957  # 30 years of 365 days and the leap days of 1984, 1988, 1992, 1996, 2000, 2004 and 2008


def _load() -> ModuleType:
    path = ROOT / "intercomparison" / "t3_global_sample.py"
    spec = importlib.util.spec_from_file_location("t3_global_sample", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["t3_global_sample"] = module
    spec.loader.exec_module(module)
    return module


t3 = _load()


def _centers(first: float, count: int) -> np.ndarray:
    return first + 0.5 * np.arange(count)


def _arrays(ratios: np.ndarray, pet_rate: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Constant monthly fields whose 1981-2010 aridity is ``ratios`` (lat, lon)."""
    pet = np.full((TIMES.size, *ratios.shape), pet_rate, dtype="<f4")
    pre = np.broadcast_to(ratios * pet_rate * WINDOW_DAYS / 360, pet.shape).astype("<f4")
    return pre, pet


def _write(path: Path, name: str, values: np.ndarray, lat: np.ndarray, lon: np.ndarray, **overrides: object) -> Path:
    da = xr.DataArray(
        values,
        dims=("time", "lat", "lon"),
        coords={"time": overrides.get("time", TIMES), "lat": lat, "lon": lon},
        name=name,
        attrs={"units": overrides.get("units", t3.UNITS[name])},
    )
    da.to_dataset().to_netcdf(path, engine="h5netcdf")
    return path


@pytest.fixture
def grid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """CLI arguments for a 2 x 3 grid, with the tier records redirected into ``tmp_path``."""
    ratios = np.array([[0.01, 0.1, 0.3], [0.55, 0.9, 0.9]])
    pre, pet = _arrays(ratios)
    pre = pre + np.arange(TIMES.size, dtype="<f4")[:, None, None] * 1e-4  # months differ
    pre[7, 1, 2] = np.nan  # outside the 1981-2010 window, and still ineligible
    lat, lon = _centers(30.25, 2), _centers(-100.25, 3)
    monkeypatch.setattr(t3, "SELECTION_PATH", tmp_path / "records" / "selection.json")
    monkeypatch.setattr(t3, "PROVENANCE_PATH", tmp_path / "records" / "provenance.json")
    return [
        "--pre",
        str(_write(tmp_path / "pre.nc", "pre", pre, lat, lon)),
        "--pet",
        str(_write(tmp_path / "pet.nc", "pet", pet, lat, lon)),
    ]


def test_eligibility_needs_every_month_finite_and_positive_window_pet() -> None:
    pre, pet = _arrays(np.full((1, 4), 0.3))
    pre[0, 0, 0] = np.nan  # 1901-01
    pet[-1, 0, 1] = np.inf  # 2024-12
    pet[IN_WINDOW, 0, 2] = 0  # PET elsewhere does not count
    ratio = t3.aridity_ratio(pre, pet)
    assert np.isnan(ratio[0, :3]).all()
    assert ratio[0, 3] == pytest.approx(0.3, rel=1e-6)  # float32 input
    assert t3.stratum_index(ratio).tolist() == [[-1, -1, -1, 2]]


def test_pet_is_weighted_by_the_days_in_each_month_including_leap_days() -> None:
    pet = np.ones((TIMES.size, 1, 1), dtype="<f4")  # 1 mm/day
    pre = np.ones((TIMES.size, 1, 1), dtype="<f4")  # 1 mm/month: 360 mm in the window
    pre[~IN_WINDOW] = 1000  # months outside 1981-2010 take no part
    assert t3.aridity_ratio(pre, pet)[0, 0] == pytest.approx(360 / WINDOW_DAYS, rel=1e-15)  # exact in float64


def test_each_threshold_belongs_to_the_wetter_stratum() -> None:
    below = [math.nextafter(edge, 0) for edge in (0.05, 0.20, 0.50, 0.65)]
    assert t3.stratum_index(np.array(below)).tolist() == [0, 1, 2, 3]
    assert t3.stratum_index(np.array([0.05, 0.20, 0.50, 0.65])).tolist() == [1, 2, 3, 4]
    assert t3.stratum_index(np.array([0.0, 12.0, np.nan])).tolist() == [0, 4, -1]
    assert t3.STRATA == ("hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid")


def test_selection_takes_the_first_200_of_each_stratum_in_hash_order() -> None:
    ratios = np.full((15, 15), 0.9)
    ratios[0, :3] = 0.1
    lat, lon = _centers(-3.25, 15), _centers(-1.25, 15)
    selection = t3.select_cells(*_arrays(ratios), lat, lon)

    def rank(cells: list[tuple[float, float]]) -> list[str]:
        ordered = sorted(cells, key=lambda c: hashlib.sha256(f"1612:{c[0]:.2f}:{c[1]:.2f}".encode()).hexdigest())
        return [f"{a:.2f}:{b:.2f}" for a, b in ordered]

    humid = [(a, b) for i, a in enumerate(lat) for j, b in enumerate(lon) if ratios[i, j] == 0.9]
    arid = [(lat[0], b) for b in lon[:3]]
    assert selection["cells"]["humid"] == rank(humid)[:200]
    assert selection["cells"]["arid"] == rank(arid)
    assert selection["cells"]["hyper-arid"] == []
    assert selection["strata"]["humid"]["eligible_cells"] == 222
    assert selection["strata"]["humid"]["selected_cells"] == 200
    assert selection["strata"]["arid"]["selected_cells"] == 3
    assert selection["strata"]["hyper-arid"] == {"eligible_cells": 0, "eligible_area_km2": 0.0, "selected_cells": 0}

    def area(cells: list[tuple[float, float]]) -> float:
        quarter = math.radians(0.25)
        band = 2 * 6371.0088**2 * math.radians(0.5) * math.sin(quarter)
        return math.fsum(band * math.cos(math.radians(a)) for a, _ in cells)

    # every eligible cell counts, not only the 200 selected
    assert selection["strata"]["humid"]["eligible_area_km2"] == pytest.approx(area(humid), abs=0.1)
    assert selection["strata"]["arid"]["eligible_area_km2"] == pytest.approx(area(arid), abs=0.1)


def test_cell_areas_of_the_global_grid_sum_to_the_sphere() -> None:
    area = t3.cell_area_km2(_centers(-89.75, 360))
    assert area.sum() * 720 == pytest.approx(4 * math.pi * 6371.0088**2, rel=1e-12)
    np.testing.assert_allclose(area, area[::-1], rtol=1e-12)
    # CRU TS stores the coordinates as float32; the area must not drop to that precision.
    stored = t3.cell_area_km2(_centers(-89.75, 360).astype("<f4"))
    assert stored.dtype == np.float64
    np.testing.assert_array_equal(stored, area)


def test_select_writes_the_record_once(grid: list[str]) -> None:
    assert t3.main(["select", *grid]) == 0
    selection = json.loads(t3.SELECTION_PATH.read_text())
    assert selection["seed"] == 1612
    assert selection["cap_per_stratum"] == 200
    assert selection["cells"] == {
        "hyper-arid": ["30.25:-100.25"],
        "arid": ["30.25:-99.75"],
        "semi-arid": ["30.25:-99.25"],
        "dry sub-humid": ["30.75:-100.25"],
        "humid": ["30.75:-99.75"],  # 30.75:-99.25 has a NaN month
    }
    before = t3.SELECTION_PATH.read_bytes()
    with pytest.raises(SystemExit, match="already selected"):
        t3.main(["select", *grid])
    assert t3.SELECTION_PATH.read_bytes() == before


def _expected_digest(pre_path: str, pet_path: str, cells: list[tuple[int, int]]) -> str:
    with xr.open_dataset(pre_path) as pre, xr.open_dataset(pet_path) as pet:
        parts = [
            np.array([pre["lat"].values[i] for i, _ in cells], dtype="<f8"),
            np.array([pre["lon"].values[j] for _, j in cells], dtype="<f8"),
            np.array([pre["pre"].values[:, i, j] for i, j in cells], dtype="<f4"),
            np.array([pet["pet"].values[:, i, j] for i, j in cells], dtype="<f4"),
        ]
    return hashlib.sha256(b"".join(part.tobytes() for part in parts)).hexdigest()


def test_prepare_checks_the_documented_digest_and_writes_the_tier(grid: list[str], tmp_path: Path) -> None:
    assert t3.main(["select", *grid]) == 0
    cells = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]  # strata in rule order
    digest = _expected_digest(grid[1], grid[3], cells)
    t3.PROVENANCE_PATH.write_text(json.dumps({"checksum_sha256": digest}))
    out = tmp_path / "tier.nc"
    assert t3.main(["prepare", *grid, "--out", str(out)]) == 0
    with xr.open_dataset(out) as tier, xr.open_dataset(grid[1]) as pre:
        assert dict(tier.sizes) == {"cell": 5, "time": 1488}
        assert tier["stratum"].values.tolist() == list(t3.STRATA)
        assert tier["lat"].values.tolist() == [30.25, 30.25, 30.25, 30.75, 30.75]
        assert tier["pre"].attrs["units"] == "mm/month"
        assert tier["pet"].attrs["units"] == "mm/day"
        assert "Climatic Research Unit (University of East Anglia) and Met Office" in tier.attrs["history"]
        np.testing.assert_array_equal(tier["pre"].isel(cell=4).values, pre["pre"].isel(lat=1, lon=1).values)
        np.testing.assert_array_equal(tier["time"].values, pre["time"].values)
        assert t3.content_digest(tier) == digest
    assert not list(tmp_path.glob(".t3-*"))
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        t3.main(["prepare", *grid, "--out", str(out)])


def test_prepare_publishes_nothing_on_a_digest_mismatch(grid: list[str], tmp_path: Path) -> None:
    assert t3.main(["select", *grid]) == 0
    cells = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
    t3.PROVENANCE_PATH.write_text(json.dumps({"checksum_sha256": _expected_digest(grid[1], grid[3], cells)}))
    with xr.open_dataset(grid[3]) as source:
        changed = source.load()
    changed["pet"][1400, 1, 1] += 0.1  # one value of one selected cell
    changed.to_netcdf(tmp_path / "changed.nc", engine="h5netcdf")
    out = tmp_path / "tier.nc"
    argv = ["prepare", *grid[:3], str(tmp_path / "changed.nc"), "--out", str(out)]
    assert t3.main(argv) == 1
    assert not out.exists()
    assert not list(tmp_path.glob(".t3-*"))


def _pin(grid: list[str]) -> None:
    """Select on the fixture grid and record the digest of its five cells."""
    assert t3.main(["select", *grid]) == 0
    cells = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
    t3.PROVENANCE_PATH.write_text(json.dumps({"checksum_sha256": _expected_digest(grid[1], grid[3], cells)}))


def test_prepare_keeps_the_hash_order_within_a_stratum(grid: list[str], tmp_path: Path) -> None:
    lat, lon = _centers(30.25, 2), _centers(-100.25, 3)
    pre, pet = _arrays(np.full((2, 3), 0.9))
    pre = pre + np.arange(6, dtype="<f4").reshape(2, 3) * 0.01  # the cells differ
    argv = [
        "--pre",
        str(_write(tmp_path / "wet_pre.nc", "pre", pre, lat, lon)),
        "--pet",
        str(_write(tmp_path / "wet_pet.nc", "pet", pet, lat, lon)),
    ]
    cells = [(i, j) for i in range(2) for j in range(3)]
    ranked = sorted(cells, key=lambda c: hashlib.sha256(f"1612:{lat[c[0]]:.2f}:{lon[c[1]]:.2f}".encode()).hexdigest())
    names = [f"{lat[i]:.2f}:{lon[j]:.2f}" for i, j in ranked]
    assert ranked != cells  # otherwise hash order could not be told from grid order
    assert names != sorted(names)
    assert t3.main(["select", *argv]) == 0
    t3.PROVENANCE_PATH.write_text(json.dumps({"checksum_sha256": _expected_digest(argv[1], argv[3], ranked)}))
    out = tmp_path / "tier.nc"
    assert t3.main(["prepare", *argv, "--out", str(out)]) == 0
    with xr.open_dataset(out) as tier:
        assert [f"{a:.2f}:{b:.2f}" for a, b in zip(tier["lat"].values, tier["lon"].values, strict=True)] == names


def _move_a_cell_to_the_next_stratum(selection: dict) -> None:
    selection["cells"]["arid"].insert(0, selection["cells"]["hyper-arid"].pop())


def _change_a_weight(selection: dict) -> None:
    selection["strata"]["humid"]["eligible_area_km2"] += 1000


@pytest.mark.parametrize("edit", [_move_a_cell_to_the_next_stratum, _change_a_weight])
def test_prepare_refuses_a_record_the_rule_does_not_give(
    grid: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str], edit: Callable[[dict], None]
) -> None:
    _pin(grid)
    selection = json.loads(t3.SELECTION_PATH.read_text())
    edit(selection)  # neither edit changes the cells' flat order, so the content digest cannot see it
    t3.SELECTION_PATH.write_text(json.dumps(selection))
    out = tmp_path / "tier.nc"
    assert t3.main(["prepare", *grid, "--out", str(out)]) == 1
    assert "selection MISMATCH" in capsys.readouterr().err
    assert not out.exists()


def test_prepare_checks_the_output_directory_before_reading_the_grids(
    grid: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(grid)

    def unread(pre: Path, pet: Path) -> None:
        raise AssertionError("the grids were read")

    monkeypatch.setattr(t3, "load_grid", unread)
    argv = ["prepare", *grid, "--out", str(tmp_path / "missing-directory" / "tier.nc")]
    with pytest.raises(SystemExit, match="not a writable directory"):
        t3.main(argv)


def test_prepare_does_not_replace_a_concurrent_output(
    grid: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(grid)
    out = tmp_path / "tier.nc"
    extract = t3.extract

    def finish_after_another_process(*args: object) -> xr.Dataset:
        tier = extract(*args)
        out.write_bytes(b"keep")
        return tier

    monkeypatch.setattr(t3, "extract", finish_after_another_process)
    argv = ["prepare", *grid, "--out", str(out)]
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        t3.main(argv)
    assert out.read_bytes() == b"keep"
    assert not list(tmp_path.glob(".t3-*"))


@pytest.mark.parametrize(
    ("target", "name", "message"),
    [(t3.os, "link", "cannot publish the tier with a hard link"), (xr.Dataset, "to_netcdf", "disk is full")],
)
def test_prepare_leaves_nothing_behind_when_publishing_fails(
    grid: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: object, name: str, message: str
) -> None:
    _pin(grid)

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("disk is full")

    monkeypatch.setattr(target, name, fail)
    out = tmp_path / "tier.nc"
    argv = ["prepare", *grid, "--out", str(out)]
    with pytest.raises(SystemExit, match=message):
        t3.main(argv)
    assert not out.exists()
    assert not list(tmp_path.glob(".t3-*"))


def test_select_does_not_replace_a_concurrent_selection(grid: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    select_cells = t3.select_cells

    def finish_after_another_process(*args: np.ndarray) -> dict[str, object]:
        selection = select_cells(*args)
        t3.SELECTION_PATH.parent.mkdir(parents=True)
        t3.SELECTION_PATH.write_bytes(b"keep")
        return selection

    monkeypatch.setattr(t3, "select_cells", finish_after_another_process)
    argv = ["select", *grid]
    with pytest.raises(SystemExit, match="File exists"):
        t3.main(argv)
    assert t3.SELECTION_PATH.read_bytes() == b"keep"
    assert list(t3.SELECTION_PATH.parent.iterdir()) == [t3.SELECTION_PATH]


def test_selects_in_one_process_do_not_share_a_staging_file(grid: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    link = t3.os.link

    def run_another_select_first(source: Path, target: Path) -> None:
        monkeypatch.setattr(t3.os, "link", link)
        assert t3.main(["select", *grid]) == 0
        link(source, target)

    monkeypatch.setattr(t3.os, "link", run_another_select_first)
    with pytest.raises(SystemExit, match="File exists"):
        t3.main(["select", *grid])
    assert json.loads(t3.SELECTION_PATH.read_text())["seed"] == 1612
    assert list(t3.SELECTION_PATH.parent.iterdir()) == [t3.SELECTION_PATH]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"units": "mm"}, "units"),
        ({"time": TIMES + pd.DateOffset(months=1)}, "1901-01 through 2024-12"),
        ({"time": TIMES.take([0, 0, *range(2, TIMES.size)])}, "1901-01 through 2024-12"),  # missing an interior month
        ({"time": xr.date_range("1901-01-01", periods=1488, freq="MS", calendar="360_day")}, "Gregorian dates"),
        ({"time": np.arange(-828, 660)}, "Gregorian dates"),  # month ordinals, not decoded dates
    ],
)
def test_a_wrong_grid_is_refused(grid: list[str], tmp_path: Path, overrides: dict[str, object], message: str) -> None:
    pet = _arrays(np.full((2, 3), 0.3))[1]
    path = _write(tmp_path / "bad.nc", "pet", pet, _centers(30.25, 2), _centers(-100.25, 3), **overrides)
    with pytest.raises(SystemExit, match=message):
        t3.main(["select", *grid[:3], str(path)])
    assert not t3.SELECTION_PATH.exists()


@pytest.mark.parametrize(
    ("lat", "lon", "message"),
    [
        (_centers(40.25, 2), _centers(-100.25, 3), "differ in lat"),
        (30.25 + 0.25 * np.arange(2), _centers(-100.25, 3), "0.5 degree"),
        (_centers(30.25, 2), _centers(259.75, 3), "-180 to 180"),
    ],
)
def test_a_wrong_coordinate_is_refused(
    grid: list[str], tmp_path: Path, lat: np.ndarray, lon: np.ndarray, message: str
) -> None:
    path = _write(tmp_path / "bad.nc", "pet", _arrays(np.full((2, 3), 0.3))[1], lat, lon)
    with pytest.raises(SystemExit, match=message):
        t3.main(["select", *grid[:3], str(path)])


def test_t3_records_validate_follow_the_rule_and_agree_with_the_inputs_doc() -> None:
    schema = json.loads((ROOT / "tests" / "fixture" / "provenance_schema.json").read_text())
    provenance = json.loads((T3_DIR / "provenance.json").read_text(encoding="utf-8"))
    jsonschema.validate(provenance, schema)
    selection = json.loads((T3_DIR / "selection.json").read_text(encoding="utf-8"))
    sources = json.loads((T3_DIR / "sources.json").read_text(encoding="utf-8"))
    doc = INPUTS_DOC.read_text(encoding="utf-8")

    assert (selection["seed"], selection["cap_per_stratum"], selection["earth_radius_km"]) == (1612, 200, 6371.0088)
    assert f"{sum(s['eligible_cells'] for s in selection['strata'].values()):,} cells are eligible" in doc
    assert provenance["measured_stats"] == selection["strata"]
    assert provenance["checksum_sha256"] in doc
    assert list(selection["cells"]) == list(t3.STRATA)
    for name, cells in selection["cells"].items():
        stats = selection["strata"][name]
        assert len(cells) == stats["selected_cells"] == min(t3.CAP, stats["eligible_cells"]), name
        points = [tuple(float(v) for v in cell.split(":")) for cell in cells]
        assert cells == [f"{a:.2f}:{b:.2f}" for a, b in points], name
        keys = [t3.hash_key(a, b) for a, b in points]
        assert keys == sorted(keys), name
        assert all((a - 0.25) % 0.5 == 0 and (b - 0.25) % 0.5 == 0 for a, b in points), name
        row = (
            f"| {name} | {stats['eligible_cells']:,} | {stats['eligible_area_km2'] / 1e6:.2f} "
            f"| {stats['selected_cells']} |"
        )
        assert row in doc, row
    flat = [cell for cells in selection["cells"].values() for cell in cells]
    assert len(set(flat)) == len(flat)
    assert set(sources["files"]) == {"pre", "pet"}
    for name, entry in sources["files"].items():
        assert entry["url"].startswith("https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.09/"), name
        for key in ("sha256", "decompressed_sha256"):
            assert re.fullmatch(r"[0-9a-f]{64}", entry[key]), f"{name} {key}"
        assert entry["sha256"] in doc, f"{name} digest missing from inputs.md"


def test_the_rule_example_hashes_the_documented_string() -> None:
    assert t3.hash_key(33.25, -86.75) == hashlib.sha256(b"1612:33.25:-86.75").hexdigest()
