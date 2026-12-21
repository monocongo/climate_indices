"""Tests for the gridded CONUS Palmer demonstration driver (REFIMPL-37, issue 1639)."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import warnings
import zipfile
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import xarray as xr
import zarr

from climate_indices import provenance
from climate_indices.drought import palmer
from climate_indices.exceptions import ConvergenceError
from scripts import gridded_palmer_conus as conus
from scripts import prototype_gridded_scpdsi as prototype
from tests import conftest

MONTHS = 12 * (prototype.END_YEAR - prototype.START_YEAR + 1)
# nClimGrid stores latitude north to south
LAT = np.array([31.0, 30.0])
LON = np.array([-100.0, -99.0, -98.0])
# land cells as (lat index, lon index); (0, 2) and (1, 0) stay ocean
CELLS = ((0, 0), (0, 1), (1, 1), (1, 2))
ROWS, COLS = [row for row, _ in CELLS], [col for _, col in CELLS]
# what prepare records about its inputs, with each file's key standing in for its checksum
PREPARED = {"stride": 1, **{key: {"sha256": key} for key in ("prcp", "tavg", "usgs_awc")}}


@pytest.fixture(autouse=True)
def _keep_library_log_level() -> Iterator[None]:
    """``main`` quiets the library's logger for the process; give the level back to the tests that follow."""
    log = logging.getLogger("climate_indices")
    level = log.level
    yield
    log.setLevel(level)


@pytest.fixture(name="npz")
def _npz(tmp_path: Path) -> Path:
    rng = np.random.default_rng(1639)
    season = 1.0 + np.sin(2 * np.pi * (np.arange(MONTHS) % 12 - 3) / 12)
    precip = rng.gamma(2.0, 1.2, size=(MONTHS, len(CELLS)))
    pet = 0.2 + 2.0 * season[:, np.newaxis] * rng.uniform(0.8, 1.2, size=(MONTHS, len(CELLS)))
    awc = np.array([3.0, 5.0, np.nan, 7.0])
    arrays = {"precip": precip, "pet": pet, "awc": awc, "lat": LAT[ROWS], "lon": LON[COLS]}
    digests = {name: prototype.prepared_array_digest(values) for name, values in arrays.items()}
    path = tmp_path / "inputs.npz"
    np.savez(path, **arrays, provenance=json.dumps(PREPARED | {"arrays_sha256": digests}))
    return path


@pytest.fixture
def stub_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    native = ModuleType("stand_in")
    for kernel in conus.PALMER_KERNELS:
        setattr(native, kernel, object())
    monkeypatch.setattr(palmer, "_native", native)


def test_prepare_records_array_checksums(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import t4_nclimgrid as tier  # type: ignore[import-not-found]

    raw = tmp_path / "source"
    raw.write_bytes(b"source")
    axes = {"time": conus._months(), "lat": LAT, "lon": LON}
    climate = xr.DataArray(np.full((MONTHS, LAT.size, LON.size), 10.0), dims=tier.DIMS, coords=axes)
    monkeypatch.setattr(tier, "_window", lambda *args: climate)
    monkeypatch.setattr(prototype, "awc_raster", lambda path: raw)
    monkeypatch.setattr(prototype, "harmonized_awc", lambda *args: (np.ones((LAT.size, LON.size)), 0))
    output = tmp_path / "prepared.npz"
    prototype.prepare(raw, raw, tmp_path, tmp_path, stride=1, out=output)

    with np.load(output) as data:
        expected = {}
        for name in ("precip", "pet", "awc", "lat", "lon"):
            values = data[name]
            header = f"{values.dtype.str}:{values.shape}:".encode()
            expected[name] = hashlib.sha256(header + values.tobytes()).hexdigest()
        assert json.loads(str(data["provenance"]))["arrays_sha256"] == expected


def test_run_suite_rejects_changed_prepared_values(npz: Path, tmp_path: Path) -> None:
    with np.load(npz) as data:
        arrays = dict(data)
    arrays["awc"][0] += 1.0
    np.savez(npz, **arrays)

    with pytest.raises(SystemExit, match="prepared awc checksum mismatch"):
        conus.run_suite(npz, LAT, LON, tmp_path / "run", {}, workers=1, mode="serial")
    assert not (tmp_path / "run").exists()


def test_run_writes_the_suite_and_lists_the_failing_cell(npz: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    manifest = conus.run_suite(npz, LAT, LON, out, {"content_sha256": "abc"}, workers=1, mode="serial")

    with xr.open_zarr(out / "palmer.zarr", consolidated=False) as grid:
        assert set(grid.data_vars) == {*conus.STANDARD, *conus.SELF_CALIBRATED, "pet", "awc"}
        assert grid["pdsi"].shape == (MONTHS, LAT.size, LON.size)
        recorded = provenance.read_provenance(grid["pdsi"])
        assert recorded is not None
        assert recorded["operation"]["interface"] == "python"
        assert [(entry["role"], entry["checksum"]["value"]) for entry in recorded["inputs"]] == [
            ("precipitation", "prcp"),
            ("pet", "tavg"),
            ("awc", "usgs_awc"),
        ]
        assert grid["pdsi"].attrs[provenance.VERSION_ATTR] == recorded["software"]["version"]
        with np.load(npz) as inputs, np.errstate(all="ignore"):
            *standard, _ = palmer.pdsi(inputs["precip"][:, 3].copy(), inputs["pet"][:, 3].copy(), 7.0, 1981, 1981, 2024)
            *calibrated, _ = palmer.scpdsi(
                inputs["precip"][:, 3].copy(), inputs["pet"][:, 3].copy(), 7.0, 1981, 1981, 2024
            )
        for names, expected in ((conus.STANDARD, standard), (conus.SELF_CALIBRATED, calibrated)):
            for name, series in zip(names, expected, strict=True):
                np.testing.assert_array_equal(grid[name].values[:, 1, 2], series.astype(np.float32))
        for name in (*conus.STANDARD, *conus.SELF_CALIBRATED):
            assert np.isnan(grid[name].values[:, 1, 1]).all()  # no AWC
            assert np.isnan(grid[name].values[:, 0, 2]).all()  # ocean
        np.testing.assert_array_equal(grid["lat"].values, LAT)
        np.testing.assert_array_equal(grid["lon"].values, LON)
        assert grid.sizes["time"] == MONTHS
        assert grid["time"].values[0] == np.datetime64("1981-01-01")
        with np.load(npz) as inputs:
            np.testing.assert_array_equal(grid["awc"].values[ROWS, COLS], inputs["awc"].astype(np.float32))
            np.testing.assert_array_equal(grid["pet"].values[:, ROWS, COLS], inputs["pet"].astype(np.float32))
        for name, digests in manifest["outputs"].items():
            stored = grid[name].values[..., ROWS, COLS]
            canonical = np.where(np.isnan(stored), np.float32(np.nan), stored)
            assert hashlib.sha256(canonical.tobytes()).hexdigest() == digests["sha256_float32"], name
    assert conus._digests(np.array([-np.nan])) == conus._digests(np.array([np.nan]))

    failures = json.loads((out / "failures.json").read_text())
    for family in ("pdsi", "scpdsi"):
        assert [(cell["lat"], cell["lon"]) for cell in failures[family]["cells"]] == [(30.0, -99.0)]
        assert failures[family]["cells"][0]["awc_inches"] is None
    assert manifest["failures"] == {family: {"MissingAwc": 1} for family in ("pdsi", "scpdsi")}
    assert manifest == json.loads((out / "manifest.json").read_text())
    assert {"software", "environment", "uv_lock_sha256"} <= set(manifest)
    assert manifest["tier"] == {"content_sha256": "abc"}
    assert set(manifest["outputs"]) == {*conus.STANDARD, *conus.SELF_CALIBRATED, "pet", "awc"}
    again = conus.run_suite(npz, LAT, LON, tmp_path / "again", {"content_sha256": "abc"}, workers=1, mode="serial")
    assert again["outputs"] == manifest["outputs"]


def test_standard_palmer_covers_a_partial_last_block(npz: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with np.load(npz) as data:
        precip, pet, awc = data["precip"], data["pet"], data["awc"]
    monkeypatch.setattr(conus, "BLOCK_CELLS", 2)  # blocks of cells [0, 1] and [3]
    outputs, _ = conus.standard_palmer(precip, pet, awc)
    for cell in (0, 1, 3):
        with np.errstate(all="ignore"):
            *series, _ = palmer.pdsi(precip[:, cell].copy(), pet[:, cell].copy(), float(awc[cell]), 1981, 1981, 2024)
        # the spatial and the one-location path of the same recursion
        np.testing.assert_allclose(outputs[:, :, cell], series, rtol=0, atol=1e-10)


def test_standard_palmer_records_each_failure(npz: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with np.load(npz) as data:
        precip, pet, awc = data["precip"].copy(), data["pet"], data["awc"]
    precip[5, 0], precip[0, 3] = np.inf, np.nan
    monkeypatch.setattr(conus, "BLOCK_CELLS", 1)
    outputs, failures = conus.standard_palmer(precip, pet, awc)
    assert [(cell, reason) for cell, reason, _ in failures] == [
        (0, "InfiniteClimateInput"),
        (2, "MissingAwc"),
        (3, "NotCalibrated"),
    ]
    assert np.isnan(outputs[:, :, [0, 2, 3]]).all()
    assert np.isfinite(outputs[:, :, 1]).all()


def test_cell_indices_rejects_a_value_off_the_grid() -> None:
    for value in (30.5, 32.0):
        with pytest.raises(ValueError, match="not on the supplied grid"):
            conus.cell_indices(LAT, np.array([value]))


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("stride", "not the full grid"),
        ("precip file", "not the file"),
        ("soil", "not the pre-registered gNATSGO file"),
        ("tier digest", "content digest MISMATCH"),
        ("runtime policy", "floating-point reporting policy"),
    ],
)
@pytest.mark.usefixtures("stub_kernels")
def test_run_refuses_unverified_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, message: str
) -> None:
    import t4_nclimgrid as tier  # type: ignore[import-not-found]

    prcp, tavg = tmp_path / "prcp.nc", tmp_path / "tavg.nc"
    prcp.write_bytes(b"prcp")
    tavg.write_bytes(b"tavg")
    prepared = {
        "stride": 2 if fault == "stride" else 1,
        "cells": prototype.FULL_GRID_CELLS,
        "prcp": tier.raw_identity(prcp),
        "tavg": tier.raw_identity(tavg),
        "usgs_awc": {"sha256": "0" * 64 if fault == "soil" else conus.USGS_AWC_SHA256},
    }
    if fault == "precip file":
        prcp.write_bytes(b"changed")
    npz = tmp_path / "full.npz"
    np.savez(npz, provenance=json.dumps(prepared))
    monkeypatch.setattr(tier, "tier_summary", lambda *args: {"content_sha256": "wrong"})
    monkeypatch.setattr(conus, "run_suite", lambda *args: pytest.fail("ran on unverified inputs"))

    with warnings.catch_warnings():
        if fault == "runtime policy":
            warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(SystemExit, match=message):
            conus.run(npz, prcp, tavg, tmp_path / "out", workers=1)
    assert not (tmp_path / "out").exists()


def test_division_assignment_and_weighted_means() -> None:
    shapely = pytest.importorskip("shapely")
    west, east = shapely.box(-101, 29, -99.5, 62), shapely.box(-99.5, 29, -98.5, 62)
    lat = np.array([30.0, 60.0, 30.0, 30.0])
    lon = np.array([-100.0, -100.0, -99.0, -90.0])
    labels, shared = conus.assign_divisions(lat, lon, [west, east])
    assert labels.tolist() == [0, 0, 1, -1]
    assert shared == 0
    values = np.array([[1.0, 4.0, 7.0, 100.0], [np.nan, 4.0, np.nan, 100.0]])
    means = conus.division_means(values, labels, np.cos(np.radians(lat)), 2)
    w30, w60 = np.cos(np.radians([30.0, 60.0]))
    # an exact closed form; 1e-12 covers float64 rounding of the two weights
    np.testing.assert_allclose(means[0], [(w30 * 1.0 + w60 * 4.0) / (w30 + w60), 7.0], rtol=1e-12)
    assert means[1, 0] == pytest.approx(4.0)
    assert np.isnan(means[1, 1])
    # the grid is read as stored, float32; widening each month inside the loop must not change a bit
    stored = conus.division_means(values.astype(np.float32), labels, np.cos(np.radians(lat)), 2)
    np.testing.assert_array_equal(stored, means)


def test_agreement_uses_only_finite_pairs() -> None:
    grid = np.array([0.0, 1.0, 2.0, 3.0, np.nan])
    reference = np.array([0.0, 1.0, 2.0, 4.0, 9.0])
    result = conus.agreement(grid, reference)
    assert result["months"] == 4
    assert result["median_abs_difference"] == 0.0
    assert result["mean_difference"] == pytest.approx(-0.25)
    assert result["share_within_0_5"] == 0.75
    assert result["pearson_r"] == pytest.approx(np.corrcoef([0, 1, 2, 3], [0, 1, 2, 4])[0, 1])
    empty = conus.agreement(np.full(3, np.nan), np.arange(3.0))
    assert empty == {
        "months": 0,
        "median_abs_difference": None,
        "mean_difference": None,
        "share_within_0_5": None,
        "pearson_r": None,
    }


def test_agreement_pins_the_absolute_median_the_bound_and_both_masks() -> None:
    grid = np.array([0.0, 0.0, 0.0, np.nan, 5.0])
    reference = np.array([0.5, 0.501, 2.0, 1.0, np.nan])
    result = conus.agreement(grid, reference)
    assert result["months"] == 3
    assert result["median_abs_difference"] == pytest.approx(0.501)
    assert result["mean_difference"] == pytest.approx(-3.001 / 3)
    assert result["share_within_0_5"] == pytest.approx(1 / 3)  # 0.5 counts, 0.501 does not
    assert result["pearson_r"] is None  # a constant series


def test_assign_divisions_follows_the_outline_and_counts_a_shared_cell_once() -> None:
    shapely = pytest.importorskip("shapely")
    triangle, square = shapely.Polygon([(0, 0), (2, 0), (0, 2)]), shapely.box(0, 0, 1, 1)
    # (1.5, 1.5) is inside the triangle's bounding box only
    labels, shared = conus.assign_divisions(np.array([0.5, 1.5]), np.array([0.5, 1.5]), [triangle, square])
    assert labels.tolist() == [0, -1]
    assert shared == 1


def test_divisions_refuses_a_run_it_cannot_identify(npz: Path, tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(SystemExit, match="did not finish"):
        conus.divisions(npz, run, tmp_path / "z.zip", tmp_path / "d.json")
    (run / "manifest.json").write_text(json.dumps({"inputs": {"stride": 2}}))
    with pytest.raises(SystemExit, match="not the inputs of the run"):
        conus.divisions(npz, run, tmp_path / "z.zip", tmp_path / "d.json")


@pytest.mark.parametrize(
    "fault", [None, "months", "values", "reference", "reference order", "reference IDs", "shapefile"]
)
def test_divisions_offsets_weights_and_pairs_each_series(
    npz: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None
) -> None:
    shapely = pytest.importorskip("shapely")
    run = tmp_path / "run"
    conus.run_suite(npz, LAT, LON, run, {}, workers=1, mode="serial")
    rows, cols = [0, 0, 1], [0, 1, 2]  # the cells with a value
    weights = np.cos(np.radians(LAT[rows]))
    with xr.open_zarr(run / "palmer.zarr", consolidated=False) as grid:
        means = {
            name: np.average(grid[name].values[:504][:, rows, cols], axis=1, weights=weights)
            for name in (*conus.STANDARD, *conus.SELF_CALIBRATED)
        }
    fixture = tmp_path / "nclimdiv"
    fixture.mkdir()
    (fixture / "divisions.json").write_text('["0101"]')
    for offset, name in enumerate(conus.STANDARD, 1):
        # January 1895 to December 2022; index 1032 is January 1981, and 99 exposes a wrong start
        reference = np.full((1, 1536), 99.0)
        reference[0, 1032:] = means[name] - offset
        np.save(fixture / f"{name}.npy", reference)
    monkeypatch.setattr(conus, "NCLIMDIV", fixture)
    monkeypatch.setattr(conus, "_division_polygons", lambda *args: [shapely.box(-101, 29, -97, 32)])
    shapefile_zip = tmp_path / "divisions.zip"
    shapefile_zip.write_bytes(b"zip")
    monkeypatch.setattr(conus, "DIVISION_POLYGONS_SHA256", hashlib.sha256(b"zip").hexdigest())
    fixture_files = [*(fixture / f"{name}.npy" for name in conus.STANDARD), fixture / "divisions.json"]
    fixture_digests = [hashlib.sha256(path.read_bytes()).hexdigest() for path in fixture_files]
    monkeypatch.setattr(conus, "NCLIMDIV_ORDERED_SHA256", hashlib.sha256("".join(fixture_digests).encode()).hexdigest())

    if fault == "months":
        shifted = np.arange("1980-01", "2024-01", dtype="datetime64[M]")
        xr.Dataset(coords={"time": shifted}).to_zarr(run / "palmer.zarr", mode="a", consolidated=False)
    elif fault == "values":
        grid = np.zeros((MONTHS, LAT.size, LON.size), dtype=np.float32)
        xr.Dataset({"pdsi": (("time", "lat", "lon"), grid)}).to_zarr(run / "palmer.zarr", mode="a", consolidated=False)
    elif fault == "reference":
        np.save(fixture / "pdsi.npy", np.zeros((1, 1536)))
    elif fault == "reference order":
        pdsi, phdi = (fixture_files[i].read_bytes() for i in (0, 1))
        fixture_files[0].write_bytes(phdi)
        fixture_files[1].write_bytes(pdsi)
    elif fault == "reference IDs":
        (fixture / "divisions.json").write_text('["0102"]')
    elif fault == "shapefile":
        shapefile_zip.write_bytes(b"different archive")

    result = tmp_path / "divisions.json"
    if fault:
        with pytest.raises(SystemExit, match=f"{fault.split()[0]}.*(mismatch|do not match)"):
            conus.divisions(npz, run, shapefile_zip, result)
        assert not result.exists()
        return
    conus.divisions(npz, run, shapefile_zip, result)

    record = json.loads(result.read_text())
    assert record["cells"] == {"land": 4, "assigned": 4, "in_two_or_more": 0}
    assert record["calibration_years"] == [1981, 2024]
    assert (
        record["nclimdiv_checksum_sha256"] == hashlib.sha256("".join(sorted(fixture_digests[:-1])).encode()).hexdigest()
    )
    for offset, (name, calibrated) in enumerate(zip(conus.STANDARD, conus.SELF_CALIBRATED, strict=True), 1):
        reference = means[name] - offset
        # 1e-9 covers float64 rounding of the weighted means, which are of order 10
        assert record["per_division"][name]["0101"]["months"] == 504
        assert record["per_division"][name]["0101"]["mean_difference"] == pytest.approx(offset, abs=1e-9)
        assert record["per_division"][calibrated]["0101"]["mean_difference"] == pytest.approx(
            (means[calibrated] - reference).mean(), abs=1e-9
        )
        assert record["summary_across_divisions"][name]["mean_difference"]["median"] == pytest.approx(offset, abs=1e-9)


def test_across_quantiles_skip_missing_measures() -> None:
    measures = ("median_abs_difference", "mean_difference", "share_within_0_5")
    records = [dict.fromkeys(measures, float(value)) | {"pearson_r": None} for value in range(11)]
    summary = conus._across(records)
    assert summary["mean_difference"] == {"min": 0, "p10": 1, "median": 5, "p90": 9, "max": 10, "divisions": 11}
    assert "pearson_r" not in summary


def test_division_polygons_follow_the_requested_order(tmp_path: Path) -> None:
    shapefile = pytest.importorskip("shapefile")
    pytest.importorskip("shapely")
    parts = {suffix: io.BytesIO() for suffix in ("shp", "shx", "dbf")}
    with shapefile.Writer(**parts) as writer:
        writer.field("CLIMDIV", "N")
        for code, west in ((101, 0), (4801, 5)):
            writer.poly([[(west, 0), (west, 1), (west + 1, 1), (west + 1, 0), (west, 0)]])
            writer.record(code)
    zipped = tmp_path / "divisions.zip"
    with zipfile.ZipFile(zipped, "w") as archive:
        for suffix, part in parts.items():
            archive.writestr(f"CONUS.shp.{suffix}", part.getvalue())

    polygons = conus._division_polygons(zipped, ["4801", "0101"])

    assert [polygon.bounds[0] for polygon in polygons] == [5.0, 0.0]
    with pytest.raises(SystemExit, match="no polygon for divisions"):
        conus._division_polygons(zipped, ["0102"])
    with zipfile.ZipFile(zipped, "a") as archive:
        archive.writestr("other.shp", b"")
    with pytest.raises(SystemExit, match=r"expected one \.shp member"):
        conus._division_polygons(zipped, ["0101"])


@pytest.mark.usefixtures("stub_kernels")
def test_parity_detects_a_divergence_and_a_one_sided_failure(npz: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def pdsi(*args: object) -> tuple[object, ...]:
        series = [np.ones(MONTHS) for _ in conus.STANDARD]
        if palmer._native is None:  # the Python leg
            series[0][10] += 1.0
            series[1][11] = np.nan
            series[2][12] = -1.0
        return (*series, {})

    def scpdsi(*args: object) -> tuple[object, ...]:
        if palmer._native is None:
            raise ConvergenceError("no fit")
        return (*[np.ones(MONTHS) for _ in conus.SELF_CALIBRATED], {})

    monkeypatch.setattr(palmer, "pdsi", pdsi)
    monkeypatch.setattr(palmer, "scpdsi", scpdsi)

    record = conus.parity_sample(npz, stride=1)

    assert record["outputs"]["pdsi"]["max_abs_difference"] == 1.0
    assert record["outputs"]["phdi"]["nan_mismatches"] == 3
    assert record["outputs"]["pmdi"]["sign_mismatches"] == 3
    assert [(m["family"], m["rust"], m["python"]) for m in record["outcome_mismatches"]] == [
        ("scpdsi", None, "ConvergenceError")
    ] * 3


@pytest.mark.usefixtures("stub_kernels")
def test_parity_records_shared_failures(npz: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object) -> None:
        raise ConvergenceError("no fit")

    monkeypatch.setattr(palmer, "pdsi", fail)
    monkeypatch.setattr(palmer, "scpdsi", lambda *args: (*[np.full(MONTHS, np.nan)] * 4, None))
    record = conus.parity_sample(npz, stride=1)
    assert record["outcome_mismatches"] == []
    assert record["failed_on_both_paths"] == {"pdsi:ConvergenceError": 3, "scpdsi:AllMissing": 3}
    assert all(counts["finite_pairs"] == 0 for counts in record["outputs"].values())


@pytest.mark.usefixtures("stub_kernels")
def test_parity_stops_when_the_warning_policy_keeps_rust_off(npz: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []
    monkeypatch.setattr(palmer, "pdsi", lambda *args: calls.append(args))
    monkeypatch.setattr(palmer, "scpdsi", lambda *args: calls.append(args))

    # PYTHONWARNINGS=error::RuntimeWarning reaches the filters like this; both legs would then run Python
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(SystemExit, match="floating-point reporting policy"):
            conus.parity_sample(npz, stride=1)

    assert calls == []


@pytest.mark.parametrize("stride", [0, -1])
def test_parity_rejects_a_stride_below_one(npz: Path, stride: int) -> None:
    # a negative stride samples no cell and a zero stride raises inside range(); neither may pass for a comparison
    with pytest.raises(SystemExit, match="--stride must be at least 1"):
        conus.parity_sample(npz, stride=stride)


def test_parity_rejects_an_extension_without_palmer_kernels(npz: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(palmer, "_native", ModuleType("stale_extension"))
    with pytest.raises(SystemExit, match="missing Rust Palmer kernels"):
        conus.parity_sample(npz, stride=1)


@pytest.mark.usefixtures("stub_kernels")
@pytest.mark.parametrize(("name", "message"), [("precip", "needs float64"), ("awc", "sampled no cells")])
def test_parity_rejects_inputs_that_cannot_compare_backends(npz: Path, name: str, message: str) -> None:
    with np.load(npz) as data:
        arrays = dict(data)
    values = arrays[name].astype(np.float32) if name == "precip" else np.full(len(CELLS), np.nan)
    inputs = json.loads(str(arrays["provenance"]))
    inputs["arrays_sha256"][name] = prototype.prepared_array_digest(values)
    arrays[name] = values
    arrays["provenance"] = np.asarray(json.dumps(inputs))
    np.savez(npz, **arrays)

    with pytest.raises(SystemExit, match=message):
        conus.parity_sample(npz, stride=1)


def test_parity_counts_unequal_infinities() -> None:
    counts = {
        "max_abs_difference": 0.0,
        "nan_mismatches": 0,
        "sign_mismatches": 0,
        "infinity_mismatches": 0,
        "finite_pairs": 0,
    }
    conus._accumulate(
        {"pdsi": counts}, ["pdsi"], np.array([[np.inf, np.inf, -np.inf]]), np.array([[1.0, -np.inf, -np.inf]])
    )
    assert counts["infinity_mismatches"] == 2


def test_parity_of_a_sample_reports_the_largest_difference(npz: Path) -> None:
    conftest.import_native()
    record = conus.parity_sample(npz, stride=1)
    assert record["cells"] == 3  # the cell without AWC is not sampled
    with np.load(npz) as data:
        assert record["inputs"] == json.loads(str(data["provenance"]))
    assert record["calibration_years"] == [1981, 2024]
    assert record["outcome_mismatches"] == []
    assert record["failed_on_both_paths"] == {}
    for name in (*conus.STANDARD, *conus.SELF_CALIBRATED):
        # the Rust/Python registry bound for the Palmer kernels
        assert record["outputs"][name]["max_abs_difference"] <= 1e-10
        assert record["outputs"][name]["nan_mismatches"] == 0
        assert record["outputs"][name]["infinity_mismatches"] == 0
        assert record["outputs"][name]["sign_mismatches"] == 0
        assert record["outputs"][name]["finite_pairs"] == 3 * MONTHS
    assert palmer._native is not None


# ---- compare: two runs, cell by cell (REFIMPL-37 second-machine rerun) ----


def _run(npz: Path, out: Path) -> Path:
    conus.run_suite(npz, LAT, LON, out, {"content_sha256": "abc"}, workers=1, mode="serial")
    return out


def _compare(run_a: Path, run_b: Path, npz_a: Path, npz_b: Path, out: Path) -> dict[str, Any]:
    conus.compare(run_a, run_b, npz_a, npz_b, out)
    return json.loads(out.read_text())


def _edit_store(run: Path, name: str, edits: dict[tuple[int, int, int], float], *, update_manifest: bool) -> None:
    """Set stored values at ``(month, lat index, lon index)``; optionally keep the manifest's digest true to the store."""
    group = zarr.open_group(run / "palmer.zarr", mode="r+")
    for (month, row, col), value in edits.items():
        group[name][month, row, col] = value
    if update_manifest:
        manifest = json.loads((run / "manifest.json").read_text())
        with xr.open_zarr(run / "palmer.zarr", consolidated=False) as grid:
            values = grid[name].isel(lat=xr.DataArray(ROWS, dims="cell"), lon=xr.DataArray(COLS, dims="cell")).values
        manifest["outputs"][name]["sha256_float32"] = prototype._digest(values[np.newaxis])
        (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def _changed(record: dict[str, Any], section: str = "stored_outputs") -> list[str]:
    return [name for name, measures in record[section].items() if measures["differing"]]


def test_compare_finds_identical_runs_identical(npz: Path, tmp_path: Path) -> None:
    run_a, run_b = _run(npz, tmp_path / "a"), _run(npz, tmp_path / "b")
    out = tmp_path / "compare.json"

    assert (
        conus.main(
            [
                "compare",
                "--run-a",
                str(run_a),
                "--run-b",
                str(run_b),
                "--npz-a",
                str(npz),
                "--npz-b",
                str(npz),
                "--out",
                str(out),
            ]
        )
        == 0
    )

    record = json.loads(out.read_text())
    assert set(record["stored_outputs"]) == {*conus.STANDARD, *conus.SELF_CALIBRATED, "pet", "awc"}
    assert set(record["prepared_inputs"]) == {"precip", "pet", "awc"}
    for section in ("stored_outputs", "prepared_inputs"):
        for name, measures in record[section].items():
            assert measures["differing"] == 0, name
            assert measures["nan_position_mismatches"] == measures["sign_mismatches"] == 0, name
            assert measures["max_abs_difference"] == measures["max_relative_difference"] == 0.0, name
            assert measures["largest"] == [], name
    for name, measures in record["stored_outputs"].items():
        assert measures["digests_equal"] == {"sha256_float64": True, "sha256_float32": True}, name
    for name, measures in record["prepared_inputs"].items():
        assert measures["digest_equal"] is True, name
    assert record["stored_outputs"]["pdsi"]["compared"] == 3 * MONTHS
    assert record["stored_outputs"]["awc"]["compared"] == 3
    assert record["failures"]["pdsi"]["equal"] is True
    assert record["failures"]["bytes_equal"] is True
    assert record["runs"]["a"]["manifest_sha256"] == hashlib.sha256((run_a / "manifest.json").read_bytes()).hexdigest()
    assert {"software", "environment", "uv_lock_sha256"} <= set(record)


def test_compare_locates_and_sizes_one_perturbed_cell(npz: Path, tmp_path: Path) -> None:
    run_a, run_b = _run(npz, tmp_path / "a"), _run(npz, tmp_path / "b")
    # month 100 is May 1989; cell (row 0, col 1) is 31.0 N, 99.0 W
    with xr.open_zarr(run_a / "palmer.zarr", consolidated=False) as grid:
        before = float(grid["pdsi"].values[100, 0, 1])
    step = 0.75 if before > 0 else -0.75  # away from zero, so the sign does not change
    _edit_store(run_b, "pdsi", {(100, 0, 1): before + step}, update_manifest=True)

    record = _compare(run_a, run_b, npz, npz, tmp_path / "compare.json")

    assert _changed(record) == ["pdsi"]
    pdsi = record["stored_outputs"]["pdsi"]
    after = float(np.float32(before + step))
    size = abs(after - before)
    assert pdsi["differing"] == 1
    assert pdsi["digests_equal"] == {"sha256_float64": True, "sha256_float32": False}
    assert pdsi["max_abs_difference"] == pytest.approx(size, abs=1e-6)
    assert pdsi["max_relative_difference"] == pytest.approx(size / max(abs(before), abs(after)), rel=1e-4)
    assert pdsi["at_least"] == {"0.005": 1, "0.5": 1, "1.0": 0}
    assert pdsi["one_ulp"] == 0
    assert pdsi["more_than_one_ulp"] == 1
    assert pdsi["nan_position_mismatches"] == pdsi["sign_mismatches"] == 0
    assert pdsi["largest"] == [
        {"lat": 31.0, "lon": -99.0, "month": "1989-05", "a": before, "b": after, "abs_difference": pytest.approx(size)}
    ]
    assert record["stored_outputs"]["phdi"]["digests_equal"] == {"sha256_float64": True, "sha256_float32": True}
    assert record["prepared_inputs"]["pet"]["differing"] == 0


def test_compare_counts_a_one_float32_spacing_difference_apart_from_a_larger_one(npz: Path, tmp_path: Path) -> None:
    run_a, run_b = _run(npz, tmp_path / "a"), _run(npz, tmp_path / "b")
    with xr.open_zarr(run_a / "palmer.zarr", consolidated=False) as grid:
        first, second = float(grid["pdsi"].values[10, 0, 0]), float(grid["pdsi"].values[11, 0, 0])
    _edit_store(
        run_b,
        "pdsi",
        {(10, 0, 0): float(np.nextafter(np.float32(first), np.float32(np.inf))), (11, 0, 0): second + 1e-3},
        update_manifest=True,
    )

    pdsi = _compare(run_a, run_b, npz, npz, tmp_path / "compare.json")["stored_outputs"]["pdsi"]

    assert (pdsi["differing"], pdsi["one_ulp"], pdsi["more_than_one_ulp"]) == (2, 1, 1)
    assert pdsi["max_ulp_distance"] > 1
    assert pdsi["at_least"] == {"0.005": 0, "0.5": 0, "1.0": 0}


@pytest.mark.parametrize("fault", ["NaN", "sign", "zero"])
def test_compare_detects_a_nan_flip_and_a_sign_flip(npz: Path, tmp_path: Path, fault: str) -> None:
    run_a, run_b = _run(npz, tmp_path / "a"), _run(npz, tmp_path / "b")
    with xr.open_zarr(run_a / "palmer.zarr", consolidated=False) as grid:
        before = float(grid["pdsi"].values[200, 1, 2])
    assert before != 0.0
    after = {"NaN": np.nan, "sign": -before, "zero": 0.0}[fault]
    _edit_store(run_b, "pdsi", {(200, 1, 2): after}, update_manifest=True)

    pdsi = _compare(run_a, run_b, npz, npz, tmp_path / "compare.json")["stored_outputs"]["pdsi"]

    assert pdsi["differing"] == 1
    assert pdsi["nan_position_mismatches"] == (1 if fault == "NaN" else 0)
    # as in the parity record, a value that becomes exactly 0 no longer has its sign
    assert pdsi["sign_mismatches"] == (0 if fault == "NaN" else 1)
    # the pair with a NaN has no difference to size
    assert pdsi["compared"] == 3 * MONTHS - (1 if fault == "NaN" else 0)
    assert (pdsi["largest"] == []) == (fault == "NaN")


def test_compare_lists_the_largest_differences_largest_first(npz: Path, tmp_path: Path) -> None:
    run_a, run_b = _run(npz, tmp_path / "a"), _run(npz, tmp_path / "b")
    with xr.open_zarr(run_a / "palmer.zarr", consolidated=False) as grid:
        stored = grid["pdsi"].values
    edits = {(month, 0, 0): float(stored[month, 0, 0]) + 0.01 * (month + 1) for month in range(25)}
    _edit_store(run_b, "pdsi", edits, update_manifest=True)

    pdsi = _compare(run_a, run_b, npz, npz, tmp_path / "compare.json")["stored_outputs"]["pdsi"]

    assert pdsi["differing"] == 25
    assert [entry["month"] for entry in pdsi["largest"][:3]] == ["1983-01", "1982-12", "1982-11"]
    assert len(pdsi["largest"]) == conus.LARGEST == 20
    sizes = [entry["abs_difference"] for entry in pdsi["largest"]]
    assert sizes == sorted(sizes, reverse=True)


def test_compare_counts_an_infinity_that_the_other_run_does_not_store(npz: Path, tmp_path: Path) -> None:
    run_a, run_b = _run(npz, tmp_path / "a"), _run(npz, tmp_path / "b")
    _edit_store(run_b, "pdsi", {(200, 1, 2): np.inf}, update_manifest=True)

    pdsi = _compare(run_a, run_b, npz, npz, tmp_path / "compare.json")["stored_outputs"]["pdsi"]

    assert (pdsi["differing"], pdsi["infinity_mismatches"]) == (1, 1)
    assert pdsi["nan_position_mismatches"] == pdsi["sign_mismatches"] == 0
    assert pdsi["compared"] == 3 * MONTHS - 1  # a pair with an infinity is not finite
    assert pdsi["largest"] == []  # and has no difference to size; the counter is the record of it


def test_cell_differences_takes_a_shared_infinity_as_equal_without_a_warning() -> None:
    values = np.array([[np.inf, -np.inf, 1.0]], dtype=np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = conus.cell_differences(values, values.copy(), np.zeros(3), np.zeros(3))

    assert (found["differing"], found["infinity_mismatches"], found["compared"]) == (0, 0, 1)


def test_cell_differences_counts_a_difference_of_exactly_half_a_unit_as_reaching_it() -> None:
    first = np.zeros((1, 2), dtype=np.float32)
    second = np.array([[0.5, np.nextafter(np.float32(0.5), np.float32(0))]], dtype=np.float32)

    found = conus.cell_differences(first, second, np.zeros(2), np.zeros(2))

    assert found["at_least"]["0.5"] == 1  # A7: a difference that reaches 0.5 is not explained


def test_cell_differences_keeps_the_largest_of_many_differences_within_one_month() -> None:
    cells = 3 * conus.LARGEST
    first = np.zeros((1, cells), dtype=np.float32)
    second = first + np.arange(1, cells + 1, dtype=np.float32)  # every cell differs, by 1 to 60

    found = conus.cell_differences(first, second, np.arange(cells, dtype=float), np.zeros(cells))

    assert found["differing"] == cells
    sizes = [entry["abs_difference"] for entry in found["largest"]]
    assert sizes == [float(size) for size in range(cells, cells - conus.LARGEST, -1)]
    assert [entry["lat"] for entry in found["largest"]][:2] == [float(cells - 1), float(cells - 2)]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ordered_counts_neighbouring_floats_across_zero_as_one_step(dtype: type[np.floating[Any]]) -> None:
    tiny = np.finfo(dtype).smallest_subnormal
    values = np.array([-2 * tiny, -tiny, -0.0, 0.0, tiny, 2 * tiny], dtype=dtype)

    steps = np.diff(conus._ordered(values).astype(np.int64))

    # -0.0 and 0.0 are one value; every other neighbour pair is one representable step apart
    assert steps.tolist() == [1, 1, 0, 1, 1]


def test_cell_differences_counts_a_pair_that_straddles_zero_as_one_float32_spacing() -> None:
    tiny = np.finfo(np.float32).smallest_subnormal
    below, zero = np.array([[-tiny]], dtype=np.float32), np.array([[0.0]], dtype=np.float32)

    found = conus.cell_differences(below, zero, np.array([31.0]), np.array([-100.0]))

    assert (found["differing"], found["one_ulp"], found["more_than_one_ulp"], found["max_ulp_distance"]) == (1, 1, 0, 1)


def test_compare_refuses_a_store_that_fails_its_manifest(npz: Path, tmp_path: Path) -> None:
    run_a, run_b = _run(npz, tmp_path / "a"), _run(npz, tmp_path / "b")
    _edit_store(run_b, "pdsi", {(5, 0, 0): 123.0}, update_manifest=False)
    out = tmp_path / "compare.json"

    with pytest.raises(SystemExit, match="grid values checksum mismatch for pdsi"):
        conus.compare(run_a, run_b, npz, npz, out)
    with pytest.raises(SystemExit, match="grid values checksum mismatch for pdsi"):
        conus.compare(run_b, run_a, npz, npz, out)
    assert not out.exists()


def _shift_months(run: Path) -> None:
    """Relabel a store's months, leaving every value, and so every digest, as it was."""
    group = zarr.open_group(run / "palmer.zarr", mode="r+")
    group["time"][:] = group["time"][:] + 1


def test_compare_refuses_a_store_whose_months_are_not_the_studys(npz: Path, tmp_path: Path) -> None:
    run_a, run_b = _run(npz, tmp_path / "a"), _run(npz, tmp_path / "b")
    _shift_months(run_b)
    out = tmp_path / "compare.json"

    with pytest.raises(SystemExit, match="grid months do not match the study period"):
        conus.compare(run_a, run_b, npz, npz, out)
    assert not out.exists()


def test_compare_reports_a_failure_set_difference(npz: Path, tmp_path: Path) -> None:
    run_a, run_b = _run(npz, tmp_path / "a"), _run(npz, tmp_path / "b")
    failures = json.loads((run_b / "failures.json").read_text())
    failures["pdsi"]["cells"][0]["reason"] = "NotCalibrated"
    failures["scpdsi"]["cells"] = []
    (run_b / "failures.json").write_text(json.dumps(failures, indent=1) + "\n")
    manifest = json.loads((run_b / "manifest.json").read_text())
    manifest["failures"] = {"pdsi": {"NotCalibrated": 1}, "scpdsi": {}}
    (run_b / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    record = _compare(run_a, run_b, npz, npz, tmp_path / "compare.json")

    assert record["failures"]["bytes_equal"] is False
    assert record["failures"]["pdsi"] == {
        "equal": False,
        "count_a": 1,
        "count_b": 1,
        "only_in_a": [[30.0, -99.0, "MissingAwc"]],
        "only_in_b": [[30.0, -99.0, "NotCalibrated"]],
    }
    assert record["failures"]["scpdsi"]["only_in_a"] == [[30.0, -99.0, "MissingAwc"]]
    assert record["failures"]["scpdsi"]["only_in_b"] == []
    assert _changed(record) == []


def test_compare_refuses_a_failure_list_that_its_manifest_does_not_count(npz: Path, tmp_path: Path) -> None:
    run_a, run_b = _run(npz, tmp_path / "a"), _run(npz, tmp_path / "b")
    for run in (run_a, run_b):  # both lists lose the same entry, so the two still agree with each other
        failures = json.loads((run / "failures.json").read_text())
        failures["scpdsi"]["cells"] = []
        (run / "failures.json").write_text(json.dumps(failures, indent=1) + "\n")
    out = tmp_path / "compare.json"

    with pytest.raises(SystemExit, match="failures.json does not hold the failures its manifest counts"):
        conus.compare(run_a, run_b, npz, npz, out)
    assert not out.exists()


def test_compare_separates_an_input_difference_from_a_stored_one(npz: Path, tmp_path: Path) -> None:
    with np.load(npz) as data:
        arrays = dict(data)
    arrays["pet"] = arrays["pet"].copy()
    # the cell without AWC: its outputs are NaN and 1e-9 is below float32 spacing, so the stored grids stay equal
    arrays["pet"][5, 2] += 1e-9
    inputs = json.loads(str(arrays["provenance"]))
    inputs["arrays_sha256"]["pet"] = prototype.prepared_array_digest(arrays["pet"])
    arrays["provenance"] = np.asarray(json.dumps(inputs))
    other = tmp_path / "other.npz"
    np.savez(other, **arrays)
    run_a, run_b = _run(npz, tmp_path / "a"), _run(other, tmp_path / "b")

    record = _compare(run_a, run_b, npz, other, tmp_path / "compare.json")

    assert _changed(record) == []
    assert _changed(record, "prepared_inputs") == ["pet"]
    pet = record["prepared_inputs"]["pet"]
    assert pet["differing"] == 1
    assert pet["max_abs_difference"] == pytest.approx(1e-9, rel=1e-3)
    assert pet["digest_equal"] is False
    assert record["prepared_inputs"]["precip"]["digest_equal"] is True


def test_compare_refuses_an_npz_that_is_not_the_runs_or_other_cells(npz: Path, tmp_path: Path) -> None:
    run_a = _run(npz, tmp_path / "a")
    with np.load(npz) as data:
        arrays = dict(data)
    reversed_cells = {
        key: value[::-1].copy() if value.ndim and key != "provenance" else value for key, value in arrays.items()
    }
    inputs = json.loads(str(arrays["provenance"]))
    inputs["arrays_sha256"] = {
        name: prototype.prepared_array_digest(reversed_cells[name]) for name in ("precip", "pet", "awc", "lat", "lon")
    }
    # time runs along axis 0 of precip and pet, so only the cell axis is reversed
    for name in ("precip", "pet"):
        reversed_cells[name] = arrays[name][:, ::-1].copy()
        inputs["arrays_sha256"][name] = prototype.prepared_array_digest(reversed_cells[name])
    reversed_cells["provenance"] = np.asarray(json.dumps(inputs))
    other = tmp_path / "other.npz"
    np.savez(other, **reversed_cells)
    run_b = _run(other, tmp_path / "b")

    with pytest.raises(SystemExit, match="not the inputs of the run"):
        conus.compare(run_a, run_b, npz, npz, tmp_path / "x.json")
    with pytest.raises(SystemExit, match="not the same cells"):
        conus.compare(run_a, run_b, npz, other, tmp_path / "x.json")
    with pytest.raises(SystemExit, match="did not finish"):
        conus.compare(run_a, tmp_path / "missing", npz, npz, tmp_path / "x.json")


def _legacy_runs(npz: Path, tmp_path: Path) -> tuple[Path, Path, Path]:
    """A prepared file without array checksums, as the A2 and A3 ``prepare`` wrote it, and two runs that record it."""
    with np.load(npz) as data:
        arrays = dict(data)
    inputs = json.loads(str(arrays["provenance"]))
    del inputs["arrays_sha256"]
    arrays["provenance"] = np.asarray(json.dumps(inputs))
    legacy = tmp_path / "legacy.npz"
    np.savez(legacy, **arrays)
    run_a, run_b = _run(npz, tmp_path / "a"), _run(npz, tmp_path / "b")
    for run in (run_a, run_b):  # the manifest of a run on a file without checksums
        manifest = json.loads((run / "manifest.json").read_text())
        del manifest["inputs"]["arrays_sha256"]
        (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return legacy, run_a, run_b


@pytest.mark.parametrize("name", ["pet", "awc"])
def test_compare_refuses_prepared_values_that_the_run_did_not_use(npz: Path, tmp_path: Path, name: str) -> None:
    legacy, run_a, run_b = _legacy_runs(npz, tmp_path)
    with np.load(legacy) as data:
        arrays = dict(data)
    arrays[name] = arrays[name] + 1e-9  # the provenance, all that ties such a file to a run, is unchanged
    other = tmp_path / "other.npz"
    np.savez(other, **arrays)
    out = tmp_path / "compare.json"

    with pytest.raises(SystemExit, match=f"prepared {name} is not what the run used"):
        conus.compare(run_a, run_b, legacy, other, out)
    assert not out.exists()


def test_compare_refuses_precipitation_that_fails_its_recorded_checksum(npz: Path, tmp_path: Path) -> None:
    run_a, run_b = _run(npz, tmp_path / "a"), _run(npz, tmp_path / "b")
    with np.load(npz) as data:
        arrays = dict(data)
    arrays["precip"] = arrays["precip"] + 1e-9  # no manifest holds its digest; the file's own checksum does
    other = tmp_path / "other.npz"
    np.savez(other, **arrays)

    with pytest.raises(SystemExit, match="prepared precip checksum mismatch"):
        conus.compare(run_a, run_b, npz, other, tmp_path / "compare.json")


def test_compare_takes_a_prepared_file_without_checksums_but_not_a_wrong_one(npz: Path, tmp_path: Path) -> None:
    legacy, run_a, run_b = _legacy_runs(npz, tmp_path)
    with np.load(legacy) as data:
        arrays = dict(data)
    inputs = json.loads(str(arrays["provenance"]))

    record = _compare(run_a, run_b, legacy, legacy, tmp_path / "compare.json")

    assert record["runs"]["a"]["prepared_checksums_recorded"] is False
    assert record["prepared_inputs"]["precip"]["digest_equal"] is True
    assert record["prepared_inputs"]["precip"]["sha256"]["a"] == prototype.prepared_array_digest(arrays["precip"])
    # a checksum that is recorded is still enforced, and the other commands still need one
    inputs["arrays_sha256"] = {"awc": "0" * 64}
    arrays["provenance"] = np.asarray(json.dumps(inputs))
    np.savez(tmp_path / "wrong.npz", **arrays)
    with pytest.raises(SystemExit, match="prepared awc checksum mismatch"):
        conus._read_prepared(tmp_path / "wrong.npz", "awc", allow_unchecked=True)
    with pytest.raises(SystemExit, match="prepared awc checksum mismatch"):
        conus._read_prepared(legacy, "awc")


# ---- extract: the map data the figures read ----


@pytest.fixture(name="map_setup")
def _map_setup(npz: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    shapely = pytest.importorskip("shapely")
    run = _run(npz, tmp_path / "run")
    fixture = tmp_path / "nclimdiv"
    fixture.mkdir()
    (fixture / "divisions.json").write_text('["0101", "0102"]')
    for name in conus.STANDARD:
        np.save(fixture / f"{name}.npy", np.zeros((2, 1536)))
    digests = [hashlib.sha256((fixture / f"{name}.npy").read_bytes()).hexdigest() for name in conus.STANDARD]
    digests.append(hashlib.sha256((fixture / "divisions.json").read_bytes()).hexdigest())
    monkeypatch.setattr(conus, "NCLIMDIV", fixture)
    monkeypatch.setattr(conus, "NCLIMDIV_ORDERED_SHA256", hashlib.sha256("".join(digests).encode()).hexdigest())
    # lon -100 is in the first division; -99 and -98 are in the second
    boxes = [shapely.box(-101, 29, -99.5, 32), shapely.box(-99.5, 29, -97, 32)]
    monkeypatch.setattr(conus, "_division_polygons", lambda *args: boxes)
    shapefile_zip = tmp_path / "divisions.zip"
    shapefile_zip.write_bytes(b"zip")
    monkeypatch.setattr(conus, "DIVISION_POLYGONS_SHA256", hashlib.sha256(b"zip").hexdigest())
    return {"run": run, "zip": shapefile_zip, "out": tmp_path / "maps.npz"}


def test_extract_writes_the_drought_month_and_the_division_of_each_cell(npz: Path, map_setup: dict[str, Path]) -> None:
    run, out = map_setup["run"], map_setup["out"]

    assert (
        conus.main(
            [
                "extract",
                "--npz",
                str(npz),
                "--out-dir",
                str(run),
                "--shapefile",
                str(map_setup["zip"]),
                "--out",
                str(out),
            ]
        )
        == 0
    )

    with np.load(out, allow_pickle=False) as maps, xr.open_zarr(run / "palmer.zarr", consolidated=False) as grid:
        july_2012 = 12 * (2012 - 1981) + 6
        assert grid["time"].values[july_2012] == np.datetime64("2012-07-01")
        stored = grid["pdsi"].values[july_2012]
        assert maps["pdsi"].dtype == np.float32
        np.testing.assert_array_equal(maps["pdsi"], stored)  # as stored, NaN off land
        assert np.isnan(maps["pdsi"][0, 2])  # ocean
        assert np.isnan(maps["pdsi"][1, 1])  # no AWC
        assert np.isfinite(maps["pdsi"][[0, 0, 1], [0, 1, 2]]).all()
        np.testing.assert_array_equal(maps["lat"], LAT)
        np.testing.assert_array_equal(maps["lon"], LON)
        assert maps["division"].dtype == np.int16
        # every land cell has a division, including the one with no AWC; the sea does not
        assert maps["division"].tolist() == [[0, 1, -1], [-1, 1, 1]]
        assert maps["codes"].tolist() == ["0101", "0102"]
        assert str(maps["month"]) == "2012-07"
        assert str(maps["run_manifest_sha256"]) == hashlib.sha256((run / "manifest.json").read_bytes()).hexdigest()
        assert str(maps["shapefile_sha256"]) == hashlib.sha256(b"zip").hexdigest()


@pytest.mark.parametrize("fault", ["store", "shapefile", "off land", "fixture", "months"])
def test_extract_refuses_what_it_cannot_verify(
    npz: Path, map_setup: dict[str, Path], monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    run, out = map_setup["run"], map_setup["out"]
    message = {
        "store": "grid values checksum mismatch for pdsi",
        "shapefile": "shapefile checksum mismatch",
        "off land": "not NaN off the land cells",
        "fixture": "reference fixture checksum mismatch",
        "months": "grid months do not match the study period",
    }[fault]
    if fault == "store":
        _edit_store(run, "pdsi", {(378, 0, 0): 1.5}, update_manifest=False)
    elif fault == "shapefile":
        map_setup["zip"].write_bytes(b"another archive")
    elif fault == "off land":
        _edit_store(
            run, "pdsi", {(378, 0, 2): 1.5}, update_manifest=False
        )  # the ocean cell; the digest covers land only
    elif fault == "months":
        _shift_months(run)
    else:
        monkeypatch.setattr(conus, "NCLIMDIV_ORDERED_SHA256", "0" * 64)

    with pytest.raises(SystemExit, match=message):
        conus.extract(npz, run, map_setup["zip"], out)
    assert not out.exists()


def test_the_committed_comparison_record_agrees_with_the_manifests_it_compares() -> None:
    """A7 reads this record, so what it says of the two runs must follow from the committed files."""
    records = Path(__file__).resolve().parents[1] / "docs/research/reference-papers"
    compare = json.loads((records / "gridded-palmer-conus-compare.json").read_text())
    runs = {
        "a": ("gridded-palmer-conus-manifest-a2.json", "gridded-palmer-conus-failures.json"),
        "b": ("gridded-palmer-conus-manifest-machine2.json", "gridded-palmer-conus-failures-machine2.json"),
    }
    for side, (manifest, failures) in runs.items():
        assert compare["runs"][side]["manifest_sha256"] == hashlib.sha256((records / manifest).read_bytes()).hexdigest()
        assert compare["runs"][side]["failures_sha256"] == hashlib.sha256((records / failures).read_bytes()).hexdigest()
    outputs_a, outputs_b = (json.loads((records / runs[side][0]).read_text())["outputs"] for side in ("a", "b"))
    assert set(compare["stored_outputs"]) == set(outputs_a) == set(outputs_b)
    for name, stored in compare["stored_outputs"].items():
        assert stored["digests_equal"] == {
            kind: outputs_a[name][kind] == outputs_b[name][kind] for kind in ("sha256_float64", "sha256_float32")
        }, name
        # the three conditions of A7 that the record can show: agreement of NaN and sign, and no difference of 0.5
        assert stored["nan_position_mismatches"] == stored["sign_mismatches"] == stored["infinity_mismatches"] == 0, (
            name
        )
        assert stored["at_least"]["0.5"] == 0, name
    assert compare["same_source_files"] is True
    assert compare["same_tier"] is True
    assert compare["failures"]["pdsi"]["equal"]
    assert compare["failures"]["scpdsi"]["equal"]


def test_a_write_that_fails_leaves_the_earlier_output_and_no_partial_file(tmp_path: Path) -> None:
    out = tmp_path / "record.json"
    out.write_text("earlier")

    def fails_midway(path: Path) -> None:
        path.write_text("trunc")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        conus._replace_when_complete(out, fails_midway)
    assert [path.name for path in tmp_path.iterdir()] == ["record.json"]
    assert out.read_text() == "earlier"

    conus._replace_when_complete(out, lambda path: path.write_text("later"))
    assert [path.name for path in tmp_path.iterdir()] == ["record.json"]
    assert out.read_text() == "later"


def test_overlapping_writes_of_one_output_do_not_share_a_staged_file(tmp_path: Path) -> None:
    out = tmp_path / "record.json"
    staged: list[Path] = []

    def inner(path: Path) -> None:
        staged.append(path)
        path.write_text("inner")

    def outer(path: Path) -> None:
        staged.append(path)
        path.write_text("outer")
        conus._replace_when_complete(out, inner)  # a second write of the same output starts before this one ends

    conus._replace_when_complete(out, outer)
    assert staged[0] != staged[1]
    assert out.read_text() == "outer"
    assert [path.name for path in tmp_path.iterdir()] == ["record.json"]


def test_extract_writes_the_same_bytes_on_a_rerun(npz: Path, map_setup: dict[str, Path], tmp_path: Path) -> None:
    again = tmp_path / "again.npz"
    for out in (map_setup["out"], again):
        conus.extract(npz, map_setup["run"], map_setup["zip"], out)
    assert map_setup["out"].read_bytes() == again.read_bytes()
    # two writes inside one 2 s ZIP timestamp would match even with the clock in them
    with zipfile.ZipFile(again) as archive:
        assert {member.date_time for member in archive.infolist()} == {(1980, 1, 1, 0, 0, 0)}
