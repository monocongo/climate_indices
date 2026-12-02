"""Tests for the T4 nClimGrid input tier tooling (issue #1721)."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import jsonschema
import numpy as np
import pandas as pd
import pytest
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
T4_DIR = ROOT / "intercomparison" / "inputs" / "t4"
INPUTS_DOC = ROOT / "docs" / "research" / "reference-papers" / "inputs.md"


def _load() -> ModuleType:
    path = ROOT / "intercomparison" / "t4_nclimgrid.py"
    spec = importlib.util.spec_from_file_location("t4_nclimgrid", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["t4_nclimgrid"] = module
    spec.loader.exec_module(module)
    return module


t4 = _load()

LAT, LON = [30.0, 31.0], [-100.0, -99.0, -98.0]


def _write(path: Path, name: str, values: np.ndarray, months: pd.DatetimeIndex) -> Path:
    da = xr.DataArray(
        values.astype("<f4"),
        dims=("time", "lat", "lon"),
        coords={"time": months, "lat": LAT, "lon": LON},
        name=name,
    )
    da.to_dataset().to_netcdf(path, engine="h5netcdf")
    return path


def _pair(tmp_path: Path, months: pd.DatetimeIndex, prcp: np.ndarray, tavg: np.ndarray) -> tuple[Path, Path]:
    return _write(tmp_path / "prcp.nc", "prcp", prcp, months), _write(tmp_path / "tavg.nc", "tavg", tavg, months)


def _data(months: pd.DatetimeIndex, sea_first_step: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Values are a function of the calendar month, so overlapping ranges agree on the overlap."""
    ordinal = (months.year * 12 + months.month - 1990 * 12).to_numpy(dtype="<f4")[:, None, None]
    cell = np.arange(6, dtype="<f4").reshape(1, 2, 3)
    prcp = ordinal * 10 + cell + 1
    prcp[:, 0, 0] = 0  # a zero land cell stays a zero
    tavg = ordinal / 7 + cell / 3 - 3
    if sea_first_step:  # sea cell at 1981-01, finite later: it must stay excluded
        prcp[:, 1, 2] = np.where(months == "1981-01-01", np.nan, 5)
    return prcp, tavg


@pytest.fixture
def window_pair(tmp_path: Path) -> tuple[Path, Path]:
    months = pd.date_range("1980-11-01", "2025-02-01", freq="MS")
    return _pair(tmp_path, months, *_data(months))


def test_summary_counts_and_mask(window_pair: tuple[Path, Path]) -> None:
    summary = t4.tier_summary(*window_pair)
    assert summary["months"] == 528
    assert summary["land_cells"] == 5
    # cell (0, 0) is zero in every window month
    assert summary["zero_land_cell_months"] == 528


def test_digest_ignores_months_outside_the_window(tmp_path: Path, window_pair: tuple[Path, Path]) -> None:
    longer = pd.date_range("1975-01-01", "2026-10-01", freq="MS")
    (tmp_path / "longer").mkdir()
    other = _pair(tmp_path / "longer", longer, *_data(longer))
    assert t4.tier_summary(*other)["content_sha256"] == t4.tier_summary(*window_pair)["content_sha256"]


def test_digest_changes_with_an_in_window_value(tmp_path: Path) -> None:
    months = pd.date_range("1981-01-01", "2024-12-01", freq="MS")
    prcp, tavg = _data(months, sea_first_step=False)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = t4.tier_summary(*_pair(tmp_path / "a", months, prcp, tavg))["content_sha256"]
    tavg[300, 1, 1] += 0.5
    b = t4.tier_summary(*_pair(tmp_path / "b", months, prcp, tavg))["content_sha256"]
    assert a != b


def test_digest_ignores_nan_payload_and_values_at_masked_cells(tmp_path: Path) -> None:
    months = pd.date_range("1981-01-01", "2024-12-01", freq="MS")
    prcp, tavg = _data(months, sea_first_step=False)
    prcp[:, 1, 2] = np.nan
    tavg[:, 1, 2] = np.nan
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
    a = t4.tier_summary(*_pair(tmp_path / "a", months, prcp, tavg))["content_sha256"]
    odd_nan = np.array([0x7FC00001], dtype="<u4").view("<f4")[0]
    prcp[:, 1, 2] = odd_nan
    tavg[:, 1, 2] = 12.5  # a finite temperature on a masked cell is dropped
    b = t4.tier_summary(*_pair(tmp_path / "b", months, prcp, tavg))["content_sha256"]
    assert a == b


def test_write_tier_round_trips_the_mask(tmp_path: Path, window_pair: tuple[Path, Path]) -> None:
    out = tmp_path / "tier.nc"
    t4.write_tier(*window_pair, out)
    with xr.open_dataset(out) as tier:
        assert tier.sizes["time"] == 528
        assert int(np.isfinite(tier["prcp"].isel(time=0)).sum()) == 5
        assert bool(np.isnan(tier["tavg"].isel(time=300, lat=1, lon=2)))
        assert tier["prcp"].attrs.get("units", "") == ""


def test_t4_records_validate_and_agree_with_the_inputs_doc() -> None:
    schema = json.loads((ROOT / "tests" / "fixture" / "provenance_schema.json").read_text())
    provenance = json.loads((T4_DIR / "provenance.json").read_text())
    jsonschema.validate(provenance, schema)
    sources = json.loads((T4_DIR / "sources.json").read_text())
    doc = INPUTS_DOC.read_text(encoding="utf-8")
    assert set(sources["files"]) == {"prcp", "tavg"}
    for name, entry in sources["files"].items():
        labels = [r["label"] for r in entry["retrievals"]]
        assert labels[0] == "pinned", name
        for retrieval in entry["retrievals"]:
            assert re.fullmatch(r"[a-f0-9]{64}", retrieval["sha256"]), name
            assert retrieval["size"] > 0
        assert entry["retrievals"][0]["sha256"] in doc, f"{name} pinned digest missing from inputs.md"
    assert provenance["checksum_sha256"] in doc
