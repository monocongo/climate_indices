"""Tests for the gridded CONUS Palmer demonstration driver (REFIMPL-37, issue 1639)."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import xarray as xr

from climate_indices import provenance
from climate_indices.drought import palmer
from scripts import gridded_palmer_conus as conus
from scripts import prototype_gridded_scpdsi as prototype

MONTHS = 12 * (prototype.END_YEAR - prototype.START_YEAR + 1)
# nClimGrid stores latitude north to south
LAT = np.array([31.0, 30.0])
LON = np.array([-100.0, -99.0, -98.0])
# land cells as (lat index, lon index); (0, 2) and (1, 0) stay ocean
CELLS = ((0, 0), (0, 1), (1, 1), (1, 2))


@pytest.fixture(name="npz")
def _npz(tmp_path: Path) -> Path:
    rng = np.random.default_rng(1639)
    season = 1.0 + np.sin(2 * np.pi * (np.arange(MONTHS) % 12 - 3) / 12)
    precip = rng.gamma(2.0, 1.2, size=(MONTHS, len(CELLS)))
    pet = 0.2 + 2.0 * season[:, np.newaxis] * rng.uniform(0.8, 1.2, size=(MONTHS, len(CELLS)))
    awc = np.array([3.0, 5.0, np.nan, 7.0])
    path = tmp_path / "inputs.npz"
    np.savez(
        path,
        precip=precip,
        pet=pet,
        awc=awc,
        lat=LAT[[row for row, _ in CELLS]],
        lon=LON[[col for _, col in CELLS]],
        provenance=json.dumps({"stride": 1}),
    )
    return path


def test_run_writes_the_suite_and_lists_the_failing_cell(npz: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    manifest = conus.run_suite(npz, LAT, LON, out, {"content_sha256": "abc"}, workers=1, mode="serial")

    with xr.open_zarr(out / "palmer.zarr", consolidated=False) as grid:
        assert set(grid.data_vars) == {*conus.STANDARD, *conus.SELF_CALIBRATED, "pet", "awc"}
        assert grid["pdsi"].shape == (MONTHS, LAT.size, LON.size)
        assert provenance.read_provenance(grid)["operation"]["interface"] == "python"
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

    failures = json.loads((out / "failures.json").read_text())
    for family in ("pdsi", "scpdsi"):
        assert [(cell["lat"], cell["lon"]) for cell in failures[family]["cells"]] == [(30.0, -99.0)]
    assert manifest == json.loads((out / "manifest.json").read_text())
    assert {"software", "environment", "uv_lock_sha256"} <= set(manifest)
    assert manifest["tier"] == {"content_sha256": "abc"}
    assert set(manifest["outputs"]) == {*conus.STANDARD, *conus.SELF_CALIBRATED, "pet", "awc"}
    again = conus.run_suite(npz, LAT, LON, tmp_path / "again", {"content_sha256": "abc"}, workers=1, mode="serial")
    assert again["outputs"] == manifest["outputs"]


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("stride", "not the full grid"),
        ("precip file", "not the file"),
        ("soil", "not the pre-registered gNATSGO file"),
        ("tier digest", "content digest MISMATCH"),
    ],
)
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
    monkeypatch.setattr(palmer, "_native", ModuleType("stand_in"))
    monkeypatch.setattr(tier, "tier_summary", lambda *args: {"content_sha256": "wrong"})
    monkeypatch.setattr(conus, "run_suite", lambda *args: pytest.fail("ran on unverified inputs"))

    with pytest.raises(SystemExit, match=message):
        conus.run(npz, prcp, tavg, tmp_path / "out", workers=1)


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


def test_divisions_refuses_a_run_it_cannot_identify(npz: Path, tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(SystemExit, match="did not finish"):
        conus.divisions(npz, run, tmp_path / "z.zip", tmp_path / "d.json")
    (run / "manifest.json").write_text(json.dumps({"inputs": {"stride": 2}}))
    with pytest.raises(SystemExit, match="not the inputs of the run"):
        conus.divisions(npz, run, tmp_path / "z.zip", tmp_path / "d.json")


def test_parity_of_a_sample_reports_the_largest_difference(npz: Path) -> None:
    if palmer._native is None:
        pytest.skip("needs the Rust extension")
    record = conus.parity_sample(npz, stride=1)
    assert record["cells"] == 3  # the cell without AWC is not sampled
    assert record["inputs"] == {"stride": 1}
    assert record["calibration_years"] == [1981, 2024]
    assert record["outcome_mismatches"] == []
    for name in (*conus.STANDARD, *conus.SELF_CALIBRATED):
        # the Rust/Python registry bound for the Palmer kernels
        assert record["outputs"][name]["max_abs_difference"] <= 1e-10
        assert record["outputs"][name]["nan_mismatches"] == 0
    assert palmer._native is not None
