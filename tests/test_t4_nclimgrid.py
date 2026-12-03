"""Tests for the T4 nClimGrid input tier tooling (issue #1721)."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import h5netcdf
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


UNITS = {"prcp": "millimeter", "tavg": "degree_Celsius"}


def _write(path: Path, name: str, values: np.ndarray, months: pd.DatetimeIndex, lat: list[float] = LAT) -> Path:
    da = xr.DataArray(
        values.astype("<f4"),
        dims=("time", "lat", "lon"),
        coords={"time": months, "lat": lat, "lon": LON},
        name=name,
        attrs={"units": UNITS[name]},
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


def test_prepare_output_round_trips_the_mask_and_digest(tmp_path: Path, pinned: tuple[Path, Path]) -> None:
    out = tmp_path / "tier.nc"
    assert t4.main(_argv("prepare", pinned, "--out", str(out))) == 0
    assert t4.tier_summary(out, out) == t4.tier_summary(*pinned)
    with xr.open_dataset(out) as tier:
        assert tier.sizes["time"] == 528
        assert int(np.isfinite(tier["prcp"].isel(time=0)).sum()) == 5
        assert bool(np.isnan(tier["tavg"].isel(time=300, lat=1, lon=2)))
        assert tier["prcp"].attrs["units"] == "millimeter"
        assert tier["tavg"].attrs["units"] == "degree_Celsius"
        assert "reduced and modified" in tier.attrs["history"]
        assert (tier["prcp"].isel(lat=0, lon=0) == 0).all()  # zeros survive


def test_t4_records_validate_and_agree_with_the_inputs_doc() -> None:
    schema = json.loads((ROOT / "tests" / "fixture" / "provenance_schema.json").read_text())
    provenance = json.loads((T4_DIR / "provenance.json").read_text())
    jsonschema.validate(provenance, schema)
    sources = json.loads((T4_DIR / "sources.json").read_text())
    doc = INPUTS_DOC.read_text(encoding="utf-8")
    assert set(sources["files"]) == {"prcp", "tavg"}
    for name, entry in sources["files"].items():
        assert entry["units"] == t4.UNITS[name]
        labels = [r["label"] for r in entry["retrievals"]]
        assert labels[0] == "pinned", name
        for retrieval in entry["retrievals"]:
            assert re.fullmatch(r"[a-f0-9]{64}", retrieval["sha256"]), name
            assert retrieval["size"] > 0
            assert retrieval["obtainable_from_endpoint"] in {"no", "probably", "yes"}, name
        assert entry["retrievals"][0]["sha256"] in doc, f"{name} pinned digest missing from inputs.md"
    assert provenance["checksum_sha256"] in doc


def _independent_digest(prcp_path: Path, tavg_path: Path) -> str:
    """The layout in the module docstring, rebuilt without the module's helpers."""
    import hashlib

    with xr.open_dataset(prcp_path) as p, xr.open_dataset(tavg_path) as t:
        p, t = (
            p["prcp"].sel(time=slice("1981-01-01", "2024-12-31")),
            t["tavg"].sel(time=slice("1981-01-01", "2024-12-31")),
        )
        mask = np.isfinite(p.values[0])
        h = hashlib.sha256()
        h.update(p["time"].values.astype("datetime64[ns]").astype("<i8").tobytes())
        h.update(p["lat"].values.astype("<f8").tobytes())
        h.update(p["lon"].values.astype("<f8").tobytes())
        for da in (p, t):
            values = np.where(mask & np.isfinite(da.values), da.values, np.float32("nan"))
            h.update(values.astype("<f4").tobytes())
        return h.hexdigest()


def test_digest_layout_matches_the_documented_definition(window_pair: tuple[Path, Path]) -> None:
    assert t4.tier_summary(*window_pair)["content_sha256"] == _independent_digest(*window_pair)


def test_slabs_canonicalise_nonfinite_values_at_land_cells_after_the_first_step() -> None:
    odd_nan = np.array([0x7FC00001], dtype="<u4").view("<f4")[0]
    values = np.array([[[1, 1, 1]], [[odd_nan, np.inf, -np.inf]]], dtype="<f4")
    da = xr.DataArray(values, dims=("time", "lat", "lon"))
    mask = t4.land_mask(da)
    assert mask.all()
    slab = next(t4.slabs(da, mask))
    np.testing.assert_array_equal(slab[1].view("<u4"), [[0x7FC00000, 0x7FC00000, 0x7FC00000]])


def test_raw_identity_matches_hashlib_and_the_s3_crc32_form(tmp_path: Path) -> None:
    import hashlib

    path = tmp_path / "x.bin"
    path.write_bytes(b"123456789")
    found = t4.raw_identity(path)
    assert found == {"size": 9, "sha256": hashlib.sha256(b"123456789").hexdigest(), "crc32": "y/Q5Jg=="}


def test_guards_exit_on_mismatched_coordinates_and_an_empty_window(tmp_path: Path) -> None:
    months = pd.date_range("1981-01-01", "1982-12-01", freq="MS")
    prcp, tavg = _data(months, sea_first_step=False)
    a = tmp_path / "a"
    a.mkdir()
    prcp_path = _write(a / "prcp.nc", "prcp", prcp, months)
    shifted = _write(a / "tavg.nc", "tavg", tavg, months, lat=[30.0, 31.5])
    with pytest.raises(SystemExit, match="differ in lat"):
        t4.tier_summary(prcp_path, shifted)
    early = pd.date_range("1975-01-01", "1976-12-01", freq="MS")
    b = tmp_path / "b"
    b.mkdir()
    e_prcp, e_tavg = _data(early, sea_first_step=False)
    e_prcp_path = _write(b / "prcp.nc", "prcp", e_prcp, early)
    e_tavg_path = _write(b / "tavg.nc", "tavg", e_tavg, early)
    with pytest.raises(SystemExit, match="no time steps"):
        t4.tier_summary(e_prcp_path, e_tavg_path)


@pytest.fixture
def pinned(tmp_path: Path, window_pair: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Point the CLI's records at the fixture files, as if they were the pinned retrieval."""
    prcp_path, tavg_path = window_pair
    sources = {
        "files": {
            "prcp": {"retrievals": [{"label": "pinned", **t4.raw_identity(prcp_path)}]},
            "tavg": {"retrievals": [{"label": "pinned", **t4.raw_identity(tavg_path)}]},
        }
    }
    records = tmp_path / "records"
    records.mkdir()
    (records / "sources.json").write_text(json.dumps(sources))
    (records / "provenance.json").write_text(
        json.dumps({"checksum_sha256": t4.tier_summary(*window_pair)["content_sha256"]})
    )
    monkeypatch.setattr(t4, "SOURCES_PATH", records / "sources.json")
    monkeypatch.setattr(t4, "PROVENANCE_PATH", records / "provenance.json")
    monkeypatch.setattr(t4, "TIER_SHAPE", (528, 2, 3))
    return window_pair


def _argv(command: str, pair: tuple[Path, Path], *extra: str) -> list[str]:
    return [command, "--prcp", str(pair[0]), "--tavg", str(pair[1]), *extra]


def test_verify_exit_codes(pinned: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    assert t4.main(_argv("verify", pinned)) == 0
    assert "matches retrieval pinned" in capsys.readouterr().out
    assert t4.main(_argv("verify", (pinned[1], pinned[1]))) == 1  # tavg bytes offered as prcp
    assert "prcp: MISMATCH" in capsys.readouterr().out
    assert t4.main(_argv("verify", (pinned[0], pinned[0]))) == 1  # prcp bytes offered as tavg
    assert "tavg: MISMATCH" in capsys.readouterr().out


def test_prepare_writes_the_tier_only_after_the_digest_matches(
    tmp_path: Path, pinned: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "tier.nc"
    assert t4.main(_argv("prepare", pinned, "--out", str(out))) == 0
    assert out.exists()
    assert "content digest matches" in capsys.readouterr().out
    t4.PROVENANCE_PATH.write_text(json.dumps({"checksum_sha256": "0" * 64}))
    other = tmp_path / "other.nc"
    assert t4.main(_argv("prepare", pinned, "--out", str(other))) == 1
    assert "content digest MISMATCH" in capsys.readouterr().err
    assert not other.exists()
    assert not list(tmp_path.glob(".t4-*"))


@pytest.mark.parametrize(("index", "name", "units"), [(0, "prcp", "inch"), (1, "tavg", None)])
def test_prepare_rejects_incorrect_or_missing_units(
    pinned: tuple[Path, Path], index: int, name: str, units: str | None
) -> None:
    with h5netcdf.File(pinned[index], "a") as dataset:
        attrs = dataset.variables[name].attrs
        if units is None:
            del attrs["units"]
        else:
            attrs["units"] = units
    argv = _argv("prepare", pinned)
    with pytest.raises(SystemExit, match=f"{name} has units"):
        t4.main(argv)


def test_prepare_requires_the_pinned_shape_even_if_the_digest_matches(
    pinned: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(t4, "TIER_SHAPE", (528, 3, 2))
    assert t4.main(_argv("prepare", pinned)) == 1
    assert "tier shape MISMATCH" in capsys.readouterr().err


def test_prepare_cleans_up_after_a_failed_write(
    tmp_path: Path, pinned: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "tier.nc"
    slabs = t4.slabs

    def fail_after_one_slab(da: xr.DataArray, mask: np.ndarray) -> Iterator[np.ndarray]:
        yield next(slabs(da, mask))
        raise OSError("write failed")

    monkeypatch.setattr(t4, "slabs", fail_after_one_slab)
    argv = _argv("prepare", pinned, "--out", str(out))
    with pytest.raises(SystemExit, match="write failed"):
        t4.main(argv)
    assert not out.exists()
    assert not list(tmp_path.glob(".t4-*"))


def test_prepare_reports_hard_link_failure(
    tmp_path: Path, pinned: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "tier.nc"

    def no_link(src: Path, dst: Path) -> None:
        raise OSError("hard links are unavailable")

    monkeypatch.setattr(t4.os, "link", no_link)
    argv = _argv("prepare", pinned, "--out", str(out))
    with pytest.raises(SystemExit, match="cannot publish the tier with a hard link"):
        t4.main(argv)
    assert not out.exists()
    assert not list(tmp_path.glob(".t4-*"))


def test_cli_reports_missing_input_and_output_paths(pinned: tuple[Path, Path], tmp_path: Path) -> None:
    verify_argv = _argv("verify", (tmp_path / "missing-input.nc", pinned[1]))
    with pytest.raises(SystemExit, match="missing-input.nc"):
        t4.main(verify_argv)
    prepare_argv = _argv("prepare", pinned, "--out", str(tmp_path / "missing-directory" / "tier.nc"))
    with pytest.raises(SystemExit, match="missing-directory"):
        t4.main(prepare_argv)


def test_prepare_does_not_replace_a_concurrent_output(
    tmp_path: Path, pinned: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "tier.nc"
    summary = t4.tier_summary

    def finish_after_other_process(prcp: Path, tavg: Path, *, staged: Path) -> dict[str, object]:
        result = summary(prcp, tavg, staged=staged)
        out.write_bytes(b"keep")
        return result

    monkeypatch.setattr(t4, "tier_summary", finish_after_other_process)
    argv = _argv("prepare", pinned, "--out", str(out))
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        t4.main(argv)
    assert out.read_bytes() == b"keep"
    assert not list(tmp_path.glob(".t4-*"))


def test_prepare_refuses_to_overwrite_an_input_or_an_existing_file(pinned: tuple[Path, Path], tmp_path: Path) -> None:
    before = pinned[0].read_bytes()
    argv = _argv("prepare", pinned, "--out", str(pinned[0]))
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        t4.main(argv)
    assert pinned[0].read_bytes() == before
    existing = tmp_path / "existing.nc"
    existing.write_bytes(b"keep")
    argv = _argv("prepare", pinned, "--out", str(existing))
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        t4.main(argv)
    assert existing.read_bytes() == b"keep"


def test_main_requires_a_subcommand_and_both_files() -> None:
    for argv in ([], ["verify"], ["verify", "--prcp", "a.nc"]):
        with pytest.raises(SystemExit) as raised:
            t4.main(argv)
        assert raised.value.code == 2


def test_partial_final_slab_and_coordinate_sensitivity(tmp_path: Path) -> None:
    months = pd.date_range("1981-01-01", "1982-02-01", freq="MS")  # 14 months: a full slab and a partial one
    prcp, tavg = _data(months, sea_first_step=False)
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
    a_pair = _pair(tmp_path / "a", months, prcp, tavg)
    a = t4.tier_summary(*a_pair)
    assert a["months"] == 14
    assert a["content_sha256"] == _independent_digest(*a_pair)
    moved = (
        _write(tmp_path / "b" / "prcp.nc", "prcp", prcp, months, lat=[30.0, 31.5]),
        _write(tmp_path / "b" / "tavg.nc", "tavg", tavg, months, lat=[30.0, 31.5]),
    )
    assert t4.tier_summary(*moved)["content_sha256"] != a["content_sha256"]
