"""Tests for the gridded CONUS Palmer demonstration driver (REFIMPL-37, issue 1639)."""

from __future__ import annotations

import hashlib
import io
import json
import warnings
import zipfile
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import xarray as xr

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
