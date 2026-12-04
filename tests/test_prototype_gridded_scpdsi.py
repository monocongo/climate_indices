"""Tests for the gridded scPDSI prototype driver (REFIMPL-36, issue 1638)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import xarray as xr

from climate_indices.drought import palmer
from climate_indices.exceptions import ConvergenceError
from scripts import prototype_gridded_scpdsi as prototype

CELLS = 5


@pytest.fixture(name="grid")
def _grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    months = 12 * (prototype.END_YEAR - prototype.START_YEAR + 1)
    rng = np.random.default_rng(1638)
    season = 1.0 + np.sin(2 * np.pi * (np.arange(months) % 12 - 3) / 12)
    precip = rng.gamma(2.0, 1.2, size=(months, CELLS))
    pet = 0.2 + 2.0 * season[:, np.newaxis] * rng.uniform(0.8, 1.2, size=(months, CELLS))
    return precip, pet, np.linspace(3.0, 9.0, CELLS)


@pytest.mark.parametrize("mode", prototype.MODES)
def test_driver_matches_direct_calls(grid: tuple[np.ndarray, np.ndarray, np.ndarray], mode: str) -> None:
    precip, pet, awc = grid
    # more chunks than the pooled driver keeps uncollected (twice the workers)
    outputs, failures = prototype.run_grid(precip, pet, awc, mode, workers=2, chunk=1)
    assert failures == []
    for cell in range(CELLS):
        with np.errstate(all="ignore"):
            *series, _ = palmer.scpdsi(
                precip[:, cell].copy(),
                pet[:, cell].copy(),
                float(awc[cell]),
                prototype.START_YEAR,
                prototype.START_YEAR,
                prototype.END_YEAR,
            )
        for index, expected in enumerate(series):
            np.testing.assert_array_equal(outputs[index, :, cell], expected)


def test_a_failing_cell_is_recorded_and_the_rest_still_run(
    grid: tuple[np.ndarray, np.ndarray, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    precip, pet, awc = grid
    awc[3] = np.nan
    real = palmer.scpdsi

    def flaky(precips: np.ndarray, pet: np.ndarray, awc: float, start: int, initial: int, final: int) -> object:
        if np.array_equal(precips, precip[:, 1]):
            raise ConvergenceError("no contracting fit", algorithm="duration_factors")
        return real(precips, pet, awc, start, initial, final)

    monkeypatch.setattr(palmer, "scpdsi", flaky)
    outputs, failures = prototype.run_grid(precip, pet, awc, "serial", workers=1, chunk=2)
    assert [(cell, kind) for cell, kind, _ in failures] == [(1, "ConvergenceError"), (3, "MissingAwc")]
    assert np.isnan(outputs[:, :, [1, 3]]).all()
    assert np.isfinite(outputs[0, :, [0, 2, 4]]).all()


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_a_pooled_run_records_its_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, grid: tuple[np.ndarray, np.ndarray, np.ndarray], mode: str
) -> None:
    precip, pet, awc = grid
    precip[2, 2] = np.inf
    awc[3] = np.nan
    inputs = tmp_path / "subset.npz"
    np.savez(inputs, precip=precip, pet=pet, awc=awc, lat=40.0 + np.arange(CELLS), lon=-100.0 - np.arange(CELLS))
    if palmer._native is None:
        monkeypatch.setattr(palmer, "_native", ModuleType("unused_native"))
    monkeypatch.setattr(prototype, "_rss_bytes", lambda **_: 0)
    record = prototype.run(inputs, mode, workers=2, repeat=1)
    assert json.loads(json.dumps(record, allow_nan=False))["failures"] == [
        {
            "cell": 2,
            "lat": 42.0,
            "lon": -102.0,
            "awc_inches": float(awc[2]),
            "class": "InfiniteClimateInput",
            "message": "precipitation or PET contains infinity",
        },
        {
            "cell": 3,
            "lat": 43.0,
            "lon": -103.0,
            "awc_inches": None,
            "class": "MissingAwc",
            "message": "no available water capacity for this cell",
        },
    ]
    assert record["failure_classes"] == {"InfiniteClimateInput": 1, "MissingAwc": 1}


def test_serial_reports_an_all_failed_grid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = tmp_path / "failed.npz"
    months = 12 * (prototype.END_YEAR - prototype.START_YEAR + 1)
    column = np.zeros((months, 1))
    np.savez(inputs, precip=column, pet=column, awc=[np.nan], lat=[40.0], lon=[-100.0])
    monkeypatch.setattr(palmer, "_native", ModuleType("unused_native"))
    monkeypatch.setattr(prototype, "_rss_bytes", lambda **_: 0)
    record = prototype.run(inputs, "serial", workers=1, repeat=1)
    assert record["failure_classes"] == {"MissingAwc": 1}
    assert "extension_share" not in record


def test_run_rejects_an_empty_grid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = tmp_path / "empty.npz"
    empty = np.empty(0)
    monthly = empty.reshape(12 * (prototype.END_YEAR - prototype.START_YEAR + 1), 0)
    np.savez(inputs, precip=monthly, pet=monthly, awc=empty, lat=empty, lon=empty)
    monkeypatch.setattr(palmer, "_native", ModuleType("unused_native"))
    with pytest.raises(SystemExit, match="no land cells"):
        prototype.run(inputs, "thread", workers=2, repeat=1)


@pytest.mark.parametrize("bad_calendar", [False, True])
def test_prepare_checks_months_and_records_missing_awc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_calendar: bool
) -> None:
    time = np.arange("1981-01", "2025-01", dtype="datetime64[M]").astype("datetime64[D]")
    if bad_calendar:
        time[0] = time[1]
        time[1] += np.timedelta64(1, "D")
    coords = {"time": time, "lat": [40.0, 41.0], "lon": [-101.0, -100.0]}
    values = np.full((time.size, 2, 2), 15.0)
    precip, tavg, out = tmp_path / "prcp.nc", tmp_path / "tavg.nc", tmp_path / "subset.npz"
    for name, units, path in [("prcp", "millimeter", precip), ("tavg", "degree_Celsius", tavg)]:
        xr.DataArray(values, coords=coords, dims=tuple(coords), name=name, attrs={"units": units}).to_netcdf(path)
    monkeypatch.setattr(prototype, "awc_raster", lambda _: precip)
    monkeypatch.setattr(prototype, "harmonized_awc", lambda *_: (np.full((2, 2), np.nan), 0))
    monkeypatch.setattr(prototype, "_rss_bytes", lambda: 0)
    if bad_calendar:
        with pytest.raises(SystemExit, match="expected consecutive months"):
            prototype.prepare(precip, tavg, tmp_path, tmp_path, 1, out)
        assert not out.exists()
        return
    prototype.prepare(precip, tavg, tmp_path, tmp_path, 1, out)
    with np.load(out) as data:
        provenance = json.loads(str(data["provenance"]))
    assert provenance["awc_missing_cells"] == 4
    assert provenance["awc_inches_quantiles"] == [None] * 5


def test_cli_rejects_unsupported_memory_measurement(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "win32")
        with pytest.raises(SystemExit, match="2"):
            prototype.main(["run", "--mode", "serial", "--inputs", "data.npz", "--out", "result.json"])
    assert "macOS and Linux only" in capsys.readouterr().err


def test_awc_raster_is_the_one_load_aws_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("USGS_AWC_RASTER", raising=False)
    with pytest.raises(SystemExit, match="no USGS AWC raster"):
        prototype.awc_raster(tmp_path)
    local, override = tmp_path / "usgs_awc.tif", tmp_path / "other.tif"
    local.touch()
    override.touch()
    assert prototype.awc_raster(tmp_path) == local
    monkeypatch.setenv("USGS_AWC_RASTER", str(override))
    assert prototype.awc_raster(tmp_path) == override


def test_failure_bins_count_the_cells_of_each_failing_box() -> None:
    lat = np.array([31.0, 32.0, 41.0])
    lon = np.array([-99.0, -98.0, -99.0])
    assert prototype.failure_bins(lat, lon, [0]) == [{"lat": 30, "lon": -100, "cells": 2, "failures": 1}]
