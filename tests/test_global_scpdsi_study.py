"""REFIMPL-47 study driver (intercomparison/studies/refimpl-47-global-scpdsi/study.py), on synthetic inputs."""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import xarray as xr

ROOT = Path(__file__).parent.parent


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


study = _load("refimpl47_study", ROOT / "intercomparison/studies/refimpl-47-global-scpdsi/study.py")
contract = sys.modules["contract"]

CELLS = {"arid": ["0.25:10.25"], "humid": ["-0.25:10.75", "0.25:10.75"]}
LAT, LON = np.array([-0.25, 0.25]), np.array([10.25, 10.75])


def _awc_file(path: Path, *, cellsize: str = "1") -> Path:
    grid = np.arange(180 * 360, dtype=np.int64).reshape(180, 360) + 1  # row * 360 + col + 1
    grid[0, 1] = -9999
    grid[0, 2] = 0  # no storage: missing, as the prereg registers
    header = f"ncols 360\nnrows 180\nxllcorner -180\nyllcorner -90\ncellsize {cellsize}\nNODATA_value -9999\n"
    path.write_text(header + "\n".join(" ".join(map(str, row)) for row in grid) + "\n", encoding="ascii")
    return path


def test_read_awc_maps_each_centre_to_its_degree_cell_in_inches(tmp_path: Path) -> None:
    path = _awc_file(tmp_path / "wrroot.asc")
    lat = np.array([89.75, -89.75, 0.25, -0.25, 89.25, 89.75])
    lon = np.array([-179.75, 179.75, 0.25, -0.25, -178.5, -177.75])
    expected_mm = [1, 179 * 360 + 359 + 1, 89 * 360 + 180 + 1, 90 * 360 + 179 + 1]
    awc = study.read_awc(path, lat, lon)
    np.testing.assert_array_equal(awc[:4], np.array(expected_mm) / 25.4)
    assert np.isnan(awc[4])  # NODATA at row 0, column 1
    assert np.isnan(awc[5])  # 0 at row 0, column 2


def test_read_awc_rejects_another_grid(tmp_path: Path) -> None:
    path = _awc_file(tmp_path / "half.asc", cellsize="0.5")
    with pytest.raises(SystemExit, match="1 degree global grid"):
        study.read_awc(path, LAT, LON)


def test_monthly_total_uses_the_days_of_each_month() -> None:
    totals = study.monthly_total(np.ones((study.MONTHS.size, 1)))[:, 0]
    assert totals[0] == 31  # January 1901
    assert totals[1] == 28  # February 1901
    assert totals[37] == 29  # February 1904
    assert totals.size == 1500
    assert totals.sum() == (np.datetime64("2026-01-01") - np.datetime64("1901-01-01")).astype(int)


def _cru_ts(path: Path, name: str, units: str, values: np.ndarray) -> Path:
    time = study.MONTHS.astype("datetime64[D]") + np.timedelta64(15, "D")
    data = xr.DataArray(values, dims=("time", "lat", "lon"), coords={"time": time, "lat": LAT, "lon": LON})
    xr.Dataset({name: data.assign_attrs(units=units)}).to_netcdf(path, engine="h5netcdf")
    return path


def _product(path: Path, values: np.ndarray) -> Path:
    time = study.MONTHS[study.PRODUCT_START :].astype("datetime64[D]") + np.timedelta64(15, "D")
    coords = {"time": time, "latitude": LAT[::-1], "longitude": LON}
    data = xr.DataArray(values, dims=("time", "latitude", "longitude"), coords=coords)
    encoding = {"scpdsi": {"_FillValue": -9999.0}, "time": {"units": "days since 1900-01-01 00:00:00"}}
    xr.Dataset({"scpdsi": data}).to_netcdf(path, engine="h5netcdf", encoding=encoding)
    return path


@pytest.fixture
def inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"cells": CELLS}), encoding="utf-8")
    monkeypatch.setattr(study, "SELECTION_PATH", selection)
    months = study.MONTHS.size
    grid = np.arange(months * 4, dtype=np.float64).reshape(months, 2, 2)  # value encodes (month, lat, lon)
    product = np.empty((months - study.PRODUCT_START, 2, 2))
    product[:] = [[0.0, 1.0], [10.0, np.nan]]  # 10 * latitude index + longitude index
    # latitude -0.25 (stored second), longitude 10.75 is masked; 0.25:10.75 is off the diagonal, so a swap shows
    paths = {
        "pre": _cru_ts(tmp_path / "pre.nc", "pre", "mm/month", grid),
        "pet": _cru_ts(tmp_path / "pet.nc", "pet", "mm/day", grid + 1),
        "product": _product(tmp_path / "scpdsi.nc", product),
        "awc": _awc_file(tmp_path / "wrroot.asc"),
    }
    monkeypatch.setattr(study, "PINNED", {name: contract.sha256_file(path) for name, path in paths.items()})
    return paths


def test_prepare_extracts_the_selected_cells_in_inches(tmp_path: Path, inputs: dict[str, Path]) -> None:
    study.prepare(tmp_path / "work", inputs)
    arrays, digest = study.load_prepared(tmp_path / "work")
    assert list(arrays["cell"]) == ["0.25:10.25", "-0.25:10.75", "0.25:10.75"]
    assert list(arrays["stratum"]) == ["arid", "humid", "humid"]
    months = np.arange(study.MONTHS.size) * 4
    # (lat 0.25 -> index 1, lon 10.25 -> 0) and (lat -0.25 -> 0, lon 10.75 -> 1) in the CRU TS grid
    np.testing.assert_allclose(arrays["precip"][:, 0], (months + 2) / 25.4)
    np.testing.assert_allclose(arrays["precip"][:, 1], (months + 1) / 25.4)
    np.testing.assert_allclose(arrays["precip"][:, 2], (months + 3) / 25.4)
    days = study.monthly_total(np.ones((study.MONTHS.size, 1)))[:, 0]
    np.testing.assert_allclose(arrays["pet"][:, 0], (months + 3) * days / 25.4)
    assert np.all(arrays["product"][:, 0] == 0.0)
    assert np.isnan(arrays["product"][:, 1]).all()
    assert np.all(arrays["product"][:, 2] == 1.0)
    assert arrays["product"].shape == (1476, 3)
    north, south = (89 * 360 + 190 + 1) / 25.4, (90 * 360 + 190 + 1) / 25.4
    np.testing.assert_allclose(arrays["awc"], [north, south, north])
    record = json.loads((tmp_path / "work/prepared.json").read_text())
    assert digest == record["prepared_sha256"]
    assert record["harness"]["git_commit"] == study._provenance.snapshot(study.ROOT).partition("+")[0]


def test_load_prepared_refuses_relabelled_strata(tmp_path: Path, inputs: dict[str, Path]) -> None:
    work = tmp_path / "work"
    study.prepare(work, inputs)
    with np.load(work / "prepared.npz") as stored:
        arrays = {name: stored[name] for name in stored.files}
    arrays["stratum"] = arrays["stratum"][::-1]
    np.savez_compressed(work / "prepared.npz", **arrays)
    with pytest.raises(SystemExit, match="prepare recorded"):
        study.load_prepared(work)


def test_prepare_refuses_a_file_that_is_not_pinned(tmp_path: Path, inputs: dict[str, Path]) -> None:
    study.PINNED["awc"] = "0" * 64
    with pytest.raises(SystemExit, match="not the pinned files"):
        study.prepare(tmp_path / "work", inputs)
    assert not (tmp_path / "work").exists()


def test_run_chunk_passes_the_registered_years(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def fake(precips: np.ndarray, pet: np.ndarray, awc: float, *years: int) -> tuple[Any, ...]:
        seen.append(years)
        return (np.zeros_like(precips),) * 4 + ({},)

    monkeypatch.setattr(study.prototype.palmer, "scpdsi", fake)
    study.prototype.run_chunk(np.ones((12, 1)), np.ones((12, 1)), np.ones(1), 0, years=study.YEARS)
    assert seen == [(1901, 1901, 2025)]


def test_compute_records_non_finite_input_without_calling_scpdsi(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def fake(precips: np.ndarray, pet: np.ndarray, awc: float, *years: int) -> tuple[Any, ...]:
        assert np.isfinite(precips).all()
        seen.append(years)
        return (np.full_like(precips, awc),) * 4 + ({},)

    monkeypatch.setattr(study.prototype.palmer, "scpdsi", fake)
    precip = np.ones((study.MONTHS.size, 3))
    precip[5, 1] = np.nan
    awc = np.array([1.0, np.nan, np.nan])
    outputs, failures = study.compute({"precip": precip, "pet": np.ones_like(precip), "awc": awc})
    # cell 1 is held back for both reasons: the driver never sees it, so its missing AWC is recorded here
    assert [(cell, kind) for cell, kind, _ in failures] == [
        (1, "MissingAwc"),
        (1, "NonFiniteClimateInput"),
        (2, "MissingAwc"),
    ]
    assert seen == [study.YEARS]  # the registered window, not run_chunk's REFIMPL-37 default
    assert np.all(outputs[:, :, 0] == 1.0)
    assert np.isnan(outputs[:, :, 1:]).all()


CLEAN = {"git_commit": "0" * 40, "git_dirty": False}


def _work(tmp_path: Path, shift: float) -> tuple[Path, dict[str, np.ndarray]]:
    """A prepared set of three cells and a run whose scPDSI is the product plus ``shift``."""
    rng = np.random.default_rng(1740)
    product = np.round(rng.normal(size=(1476, 3)) * 2, 4)
    product[:, 1] = np.nan  # masked in the product
    product[:12, 0] = np.nan  # a partly masked cell
    arrays = {
        "cell": np.array(["1.25:1.25", "2.25:2.25", "3.25:3.25"]),
        "stratum": np.array(["arid", "arid", "humid"]),
        "lat": np.array([1.25, 2.25, 3.25]),
        "lon": np.array([1.25, 2.25, 3.25]),
        "precip": np.ones((1500, 3)),
        "pet": np.ones((1500, 3)),
        "awc": np.array([5.0, 5.0, 5.0]),
        "product": product,
    }
    work = tmp_path / "work"
    work.mkdir()
    np.savez_compressed(work / "prepared.npz", **arrays)
    digest = study.prepared_digest(arrays)
    contract.write_json(work / "prepared.json", {"prepared_sha256": digest, "harness": CLEAN})
    scpdsi = np.vstack([np.zeros((24, 3)), np.nan_to_num(product, nan=0.0) + shift])
    _write_run(work, "run-1", scpdsi, digest)
    return work, arrays


def _write_run(work: Path, name: str, scpdsi: np.ndarray, digest: str) -> None:
    outputs = np.stack([scpdsi] * len(study.prototype.OUTPUTS))
    (work / name).mkdir()
    np.savez_compressed(work / name / "outputs.npz", **dict(zip(study.prototype.OUTPUTS, outputs, strict=True)))
    failures = [{"cell": "3.25:3.25", "index": 2, "class": "ConvergenceError", "message": "slope"}]
    manifest = {
        "prepared_sha256": digest,
        "output_sha256": study.prototype._digest(outputs),
        "failures": failures,
        "harness": CLEAN,
        "environment": {"machine": "arm64"},
    }
    contract.write_json(work / name / "manifest.json", manifest)


def test_compare_writes_valid_records_for_the_compared_cells_only(tmp_path: Path) -> None:
    work, _ = _work(tmp_path, shift=0.25)
    study.compare(work, None)
    document = study.metrics.read_metrics(work / "results/metrics.json")  # validates against the schema
    manifest = json.loads((work / "results/manifest.json").read_text())
    assert manifest["excluded"] == {"2.25:2.25": ["ProductMasked"], "3.25:3.25": ["ConvergenceError"]}
    assert manifest["n_units_compared"] == 1
    assert manifest["h1"] is None
    per_cell = [r for r in document["records"] if r["unit"] is not None]
    assert {r["unit"] for r in per_cell} == {"1.25:1.25"}
    agreement = next(r for r in per_cell if r["row"] == 4 and r["options"]["window"] == "1903-2025")
    assert agreement["values"]["bias"] == pytest.approx(0.25)
    assert agreement["values"]["n"] == 1476 - 12
    assert next(r for r in per_cell if r["row"] == 9 and r["options"]["window"] == "1903-2025")["values"]["value"] == (
        pytest.approx(12 / 1476)
    )
    summaries = {
        (r["options"]["window"], r["options"]["group"]): r["values"]
        for r in document["records"]
        if r["row"] == 16 and r["options"]["scalar"] == "bias"
    }
    # every sampled cell counts in n_units; only the compared one is defined (protocol: undefined values)
    counted = {"all": (3, 1), "arid": (2, 1), "humid": (1, 0)}
    assert {key: (s["n_units"], s["n_units_defined"]) for key, s in summaries.items()} == {
        (window, group): units for window in study.WINDOWS for group, units in counted.items()
    }
    assert all(r["implementations"] == ["climate_indices", "cru_scpdsi"] for r in document["records"])
    for window in study.WINDOWS:
        row = {r["row"]: r["values"] for r in per_cell if r["options"]["window"] == window}
        assert manifest["class_counts"][window].keys() == {"all", "arid", "humid"}
        for group in ("all", "arid"):
            counted = manifest["class_counts"][window][group]
            assert counted["difference_class"] == {row[5]["class"]: 1}
            assert counted["difference_class_share"] == {row[5]["class"]: 1.0}
            assert counted["confusion_matrix"] == row[8]["value"]
            assert np.sum(counted["confusion_matrix_share"]) == pytest.approx(1.0)
        humid = manifest["class_counts"][window]["humid"]  # no compared cell: zero counts, not absent
        assert humid == {
            "difference_class": {},
            "difference_class_share": {},
            "confusion_matrix": [[0] * 11] * 11,
            "confusion_matrix_share": None,
        }
    assert manifest["calibration_years"] == [1901, 2025]
    assert manifest["period_label"] == "calendar month"
    assert manifest["output_bound"] is None


@pytest.mark.parametrize(("second_shift", "passes"), [(0.25, True), (0.5, False)])
def test_compare_decides_h1_from_the_two_runs(tmp_path: Path, second_shift: float, passes: bool) -> None:
    work, arrays = _work(tmp_path, shift=0.25)
    scpdsi = np.vstack([np.zeros((24, 3)), np.nan_to_num(arrays["product"], nan=0.0) + second_shift])
    _write_run(work, "run-2", scpdsi, study.prepared_digest(arrays))
    study.compare(work, None)
    assert json.loads((work / "results/manifest.json").read_text())["h1"]["passes"] is passes


@pytest.mark.parametrize("name", ["run-1", "run-2"])
def test_compare_refuses_outputs_that_are_not_the_recorded_ones(tmp_path: Path, name: str) -> None:
    work, arrays = _work(tmp_path, shift=0.25)
    scpdsi = np.vstack([np.zeros((24, 3)), np.nan_to_num(arrays["product"], nan=0.0) + 0.25])
    _write_run(work, "run-2", scpdsi, study.prepared_digest(arrays))
    manifest = json.loads((work / name / "manifest.json").read_text())
    manifest["output_sha256"] = "0" * 64
    contract.write_json(work / name / "manifest.json", manifest)
    with pytest.raises(SystemExit, match="not the outputs its manifest records"):
        study.compare(work, None)
    assert not (work / "results").exists()


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        (None, "prepared_sha256", "q", "differ in prepared_sha256"),
        ("harness", "platform", "other", "differ in harness"),
        ("environment", "machine", "x86_64", "differ in environment"),
        ("harness", "git_dirty", True, "run-2: made from a modified working tree"),
    ],
)
def test_compare_refuses_a_run_2_that_does_not_repeat_run_1(
    tmp_path: Path, section: str | None, field: str, value: object, message: str
) -> None:
    work, arrays = _work(tmp_path, shift=0.25)
    scpdsi = np.vstack([np.zeros((24, 3)), np.nan_to_num(arrays["product"], nan=0.0) + 0.25])
    _write_run(work, "run-2", scpdsi, study.prepared_digest(arrays))
    manifest = json.loads((work / "run-2/manifest.json").read_text())
    (manifest[section] if section else manifest)[field] = value
    contract.write_json(work / "run-2/manifest.json", manifest)
    with pytest.raises(SystemExit, match=message):
        study.compare(work, None)
    assert not (work / "results").exists()


def test_registration_needs_prepare_and_both_runs_from_a_clean_compared_commit() -> None:
    environment = {"git_commit": "a" * 40, "git_dirty": False}
    good = {"harness": {"git_commit": "a" * 40, "git_dirty": False}, "prepared_sha256": "p"}
    assert study.registration_problems({"run-1": good, "run-2": good}, good, environment) == []
    stale = {**good, "harness": {"git_commit": "b" * 40, "git_dirty": True}}
    prepared = {**stale, "prepared_sha256": "q"}
    problems = study.registration_problems(
        {"run-1": stale, "run-2": None}, prepared, {**environment, "git_dirty": True}
    )
    assert problems == [
        "comparing from a modified working tree",
        f"prepare: made at {'b' * 40}, compared at {'a' * 40}",
        "prepare: made from a modified working tree",
        f"run-1: made at {'b' * 40}, compared at {'a' * 40}",
        "run-1: made from a modified working tree",
        "run-1: made from other prepared inputs",
        "run absent: run-2",
    ]


@pytest.mark.parametrize(
    "value", ["prereg/1740-0", "prereg/1740-01", "prereg/1633-1", "--upload-pack=x", "prereg/1740-1x"]
)
def test_prereg_tag_argument_rejects_other_text(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        study.prereg_tag_argument(value)


def test_prereg_tag_argument_accepts_this_ticket() -> None:
    assert study.prereg_tag_argument("prereg/1740-2") == "prereg/1740-2"


def test_preregistration_looks_the_tag_up_without_passing_it_to_git(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, ...]] = []

    def listing(*arguments: str) -> str:
        calls.append(arguments)
        return "prereg/1740-1 aaa bbb prereg/1740-1\nprereg/1740-2 ccc  \nprereg/1740-4 aaa bbb prereg/1740-1"

    monkeypatch.setattr(study, "_git", listing)
    assert study.preregistration("prereg/1740-1") == {"tag": "prereg/1740-1", "commit": "bbb"}  # annotated
    with pytest.raises(SystemExit, match="lightweight tag; the protocol requires an annotated tag"):
        study.preregistration("prereg/1740-2")  # lightweight
    with pytest.raises(SystemExit, match="lightweight tag; the protocol requires an annotated tag"):
        study.preregistration(tag="prereg/1740-4")  # lightweight, pointing at another tag's object
    with pytest.raises(SystemExit, match="no such tag"):
        study.preregistration("prereg/1740-3")
    assert all("prereg/1740" not in argument for call in calls for argument in call)


@pytest.mark.parametrize("dirty", [False, True])
def test_compare_against_the_tag_needs_a_clean_registered_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dirty: bool
) -> None:
    work, arrays = _work(tmp_path, shift=0.25)
    scpdsi = np.vstack([np.zeros((24, 3)), np.nan_to_num(arrays["product"], nan=0.0) + 0.25])
    _write_run(work, "run-2", scpdsi, study.prepared_digest(arrays))
    monkeypatch.setattr(study, "_git", lambda *arguments: f"prereg/1740-1 {'a' * 40} {'b' * 40} prereg/1740-1")
    monkeypatch.setattr(study._provenance, "environment", lambda root: {**CLEAN, "git_dirty": dirty})
    if dirty:
        with pytest.raises(SystemExit, match="not reportable"):
            study.compare(work, "prereg/1740-1")
        assert not (work / "results").exists()
        return
    study.compare(work, "prereg/1740-1")
    document = study.metrics.read_metrics(work / "results/metrics.json")  # validates against the schema
    assert document["preregistration"] == {"tag": "prereg/1740-1", "commit": "b" * 40}
    assert json.loads((work / "results/manifest.json").read_text())["h1"]["passes"] is True


def test_input_guards_stop_on_a_wrong_time_axis_or_a_missing_cell(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="not every month"):
        study._months(study.MONTHS[1:], study.MONTHS, tmp_path)
    with pytest.raises(SystemExit, match="not every month"):
        study._months(study.MONTHS + 1, study.MONTHS, tmp_path)
    with pytest.raises(SystemExit, match="no cell centred on"):
        study._positions(np.array([0.25]), ["0.75"], "lat")


@pytest.mark.parametrize(
    ("command", "message"),
    [(["prepare"], "prepare needs --pre, --pet, --product, --awc"), (["run"], "run needs --name")],
)
def test_main_names_the_missing_arguments(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: list[str], message: str
) -> None:
    with pytest.raises(SystemExit):
        study.main([*command, "--work", str(tmp_path)])
    assert message in capsys.readouterr().err


def test_compare_cells_adds_class_counts_and_matrices_over_cells() -> None:
    product = np.round(np.random.default_rng(1740).normal(size=(1476, 2)) * 2, 4)
    arrays = {"cell": np.array(["1.25:1.25", "2.25:2.25"]), "stratum": np.array(["arid", "arid"]), "product": product}
    scpdsi = np.vstack([np.zeros((24, 2)), product + [0.25, 1.5]])
    records, counts = study.compare_cells(arrays, scpdsi, {})
    for window in study.WINDOWS:
        cells = [r for r in records if r["unit"] is not None and r["options"]["window"] == window]
        classes = collections.Counter(r["values"]["class"] for r in cells if r["row"] == 5)
        matrix = sum(np.asarray(r["values"]["value"]) for r in cells if r["row"] == 8)
        assert sum(classes.values()) == 2
        for group in ("all", "arid"):
            assert counts[window][group]["difference_class"] == dict(classes)
            assert counts[window][group]["confusion_matrix"] == matrix.tolist()
            shares = counts[window][group]["difference_class_share"]
            assert shares == {name: count / 2 for name, count in classes.items()}
            assert np.sum(counts[window][group]["confusion_matrix_share"]) == pytest.approx(1.0)


def test_compare_cells_summarizes_a_sample_with_no_compared_cell() -> None:
    product = np.round(np.random.default_rng(1740).normal(size=(1476, 2)) * 2, 4)
    arrays = {"cell": np.array(["1.25:1.25", "2.25:2.25"]), "stratum": np.array(["arid", "humid"]), "product": product}
    scpdsi = np.vstack([np.zeros((24, 2)), product])

    def summaries(excluded: dict[int, list[str]], row: int) -> dict[tuple[Any, ...], Any]:
        records, _ = study.compare_cells(arrays, scpdsi, excluded)
        keys = ("window", "group", "of_row", "scalar")
        return {tuple(r["options"][k] for k in keys): r["values"] for r in records if r["row"] == row}

    nothing = {0: ["ConvergenceError"], 1: ["ConvergenceError"]}
    compared, none = summaries({}, 16), summaries(nothing, 16)
    assert none.keys() == compared.keys()  # every window, group and scalar is still reported
    sizes = {"all": 2, "arid": 1, "humid": 1}
    assert {(k[1], v["n_units"], v["n_units_defined"]) for k, v in none.items()} == {
        (group, size, 0) for group, size in sizes.items()
    }
    assert summaries(nothing, 17).keys() == none.keys()


def test_provenance_ignores_inherited_git_variables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    head = study._git("rev-parse", "HEAD")
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True, env=env)
    monkeypatch.setenv("GIT_DIR", str(tmp_path / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path))
    assert study._provenance.snapshot(study.ROOT).partition("+")[0] == head
    assert study._git("rev-parse", "HEAD") == head


def test_prepare_refuses_to_overwrite_a_prepared_set(tmp_path: Path, inputs: dict[str, Path]) -> None:
    study.prepare(tmp_path / "work", inputs)
    prepared = (tmp_path / "work/prepared.json").read_text()
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        study.prepare(tmp_path / "work", inputs)
    assert (tmp_path / "work/prepared.json").read_text() == prepared


def test_run_refuses_to_overwrite_a_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work, _ = _work(tmp_path, shift=0.25)
    (work / "run-2").mkdir()
    monkeypatch.setattr(study.conus, "_require_native", lambda: None)
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        study.run(work, "run-2")


def test_run_records_the_manifest_that_compare_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work, arrays = _work(tmp_path, shift=0.25)

    def fake_chunk(precip: np.ndarray, pet: np.ndarray, awc: np.ndarray, first: int, *, years: Any) -> tuple[Any, ...]:
        return first, np.ones((len(study.prototype.OUTPUTS), *precip.shape)), []

    monkeypatch.setattr(study.conus, "_require_native", lambda: None)
    monkeypatch.setattr(study.conus, "_identity", lambda: {"environment": {"machine": "arm64"}})
    monkeypatch.setattr(study.prototype, "run_chunk", fake_chunk)
    study.run(work, "run-2")
    manifest = json.loads((work / "run-2/manifest.json").read_text())
    assert {"prepared_sha256", "output_sha256", "years", "failures", "seconds", "harness"} <= set(manifest)
    assert manifest["prepared_sha256"] == study.prepared_digest(arrays)
    assert manifest["years"] == list(study.YEARS)
    assert manifest["failures"] == []


def test_compare_refuses_run_1_from_other_prepared_inputs(tmp_path: Path) -> None:
    work, _ = _work(tmp_path, shift=0.25)
    manifest = json.loads((work / "run-1/manifest.json").read_text())
    manifest["prepared_sha256"] = "q"
    contract.write_json(work / "run-1/manifest.json", manifest)
    with pytest.raises(SystemExit, match="run-1 was made from other prepared inputs"):
        study.compare(work, None)
    assert not (work / "results").exists()


def test_compare_needs_a_first_run(tmp_path: Path) -> None:
    work, _ = _work(tmp_path, shift=0.25)
    (work / "run-1/manifest.json").unlink()
    with pytest.raises(SystemExit, match="no run to compare"):
        study.compare(work, None)


@pytest.mark.parametrize("command", ["prepare", "run", "compare"])
def test_a_checkout_that_changes_mid_run_writes_nothing(
    tmp_path: Path, inputs: dict[str, Path], monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    work = tmp_path / "work"
    if command == "prepare":
        pass
    else:
        work, _ = _work(tmp_path, shift=0.25)
    calls: list[str] = []

    def snapshot(root: Path) -> str:
        calls.append("a" * 40 if len(calls) == 0 else "b" * 40)  # the second read sees a changed checkout
        return calls[-1]

    monkeypatch.setattr(study._provenance, "snapshot", snapshot)
    if command == "prepare":
        with pytest.raises(SystemExit, match="nothing written"):
            study.prepare(work, inputs)
        assert not work.exists()
    elif command == "run":
        monkeypatch.setattr(study.conus, "_require_native", lambda: None)
        monkeypatch.setattr(study, "compute", lambda arrays: (np.ones((4, 1500, 3)), []))
        with pytest.raises(SystemExit, match="nothing written"):
            study.run(work, "run-2")
        assert not (work / "run-2").exists()
    else:
        with pytest.raises(SystemExit, match="nothing written"):
            study.compare(work, None)
        assert not (work / "results").exists()


@pytest.mark.parametrize("case", ["units", "variable", "dims", "time"])
def test_read_cru_ts_stops_on_a_wrong_variable_units_or_time_axis(tmp_path: Path, case: str) -> None:
    values = np.ones((study.MONTHS.size, 2, 2))
    time: Any = study.MONTHS.astype("datetime64[D]") + np.timedelta64(15, "D")
    name, units = "pre", "mm/month"
    dims = ("time", "lat", "lon")
    extra: dict[str, Any] = {}
    if case == "units":
        units = "mm/day"
    if case == "variable":
        name = "tmp"
    if case == "dims":
        values = np.ones((study.MONTHS.size, 2, 2, 1))
        dims = ("time", "lat", "lon", "extra")
        extra = {"extra": [0]}
    if case == "time":
        time = np.arange(study.MONTHS.size)
    data = xr.DataArray(values, dims=dims, coords={"time": time, "lat": LAT, "lon": LON, **extra}).assign_attrs(
        units=units
    )
    path = tmp_path / f"{case}.nc"
    xr.Dataset({name: data}).to_netcdf(path, engine="h5netcdf")
    with pytest.raises(SystemExit, match="expected a variable|has units|not every month"):
        study.read_cru_ts(path, "pre", ["0.25", "-0.25"], ["10.25", "10.75"])


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["run", "--product", "other.nc", "--name", "run-1"], "run does not take --product"),
        (["run", "--prereg-tag", "prereg/1740-1", "--name", "run-1"], "run does not take --prereg-tag"),
        (["compare", "--name", "run-1"], "compare does not take --name"),
        (["prepare", "--prereg-tag", "prereg/1740-1"], "prepare does not take --prereg-tag"),
    ],
)
def test_main_refuses_an_option_its_command_does_not_use(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str], message: str
) -> None:
    with pytest.raises(SystemExit):
        study.main([*argv, "--work", str(tmp_path)])
    assert message in capsys.readouterr().err
