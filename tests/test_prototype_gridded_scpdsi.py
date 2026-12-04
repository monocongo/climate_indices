"""Tests for the gridded scPDSI prototype driver (REFIMPL-36, issue 1638)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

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

    def flaky(precips: np.ndarray, *args: object) -> object:
        if np.array_equal(precips, precip[:, 1]):
            raise ConvergenceError("no contracting fit", algorithm="duration_factors")
        return real(precips, *args)

    monkeypatch.setattr(palmer, "scpdsi", flaky)
    outputs, failures = prototype.run_grid(precip, pet, awc, "serial", workers=1, chunk=2)
    assert [(cell, kind) for cell, kind, _ in failures] == [(1, "ConvergenceError"), (3, "MissingAwc")]
    assert np.isnan(outputs[:, :, [1, 3]]).all()
    assert np.isfinite(outputs[0, :, [0, 2, 4]]).all()


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_a_pooled_run_records_its_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    inputs = tmp_path / "subset.npz"
    column = np.zeros((1, 1))
    np.savez(inputs, precip=column, pet=column, awc=np.zeros(1), lat=np.array([40.0]), lon=np.array([-100.0]))
    failed = (np.full((len(prototype.OUTPUTS), 1, 1), np.nan), [(0, "ConvergenceError", "no fit")])
    monkeypatch.setattr(palmer, "_native", object())
    monkeypatch.setattr(prototype, "_quiet", lambda: None)
    monkeypatch.setattr(prototype, "run_grid", lambda *args: failed)
    record = prototype.run(inputs, mode, workers=2, repeat=1)
    assert [(failure["cell"], failure["message"]) for failure in record["failures"]] == [(0, "no fit")]
    assert record["failure_classes"] == {"ConvergenceError": 1}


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
