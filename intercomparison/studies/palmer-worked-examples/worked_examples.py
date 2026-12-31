"""Compute the small Palmer results that the paper cites and a reader can check by hand (#2048).

* ``end_of_record_overwrite``: six months in which the end of the record rewrote a settled month before #1665. The old
  rule runs in a copy of the installed ``_palmer_pdi`` source in memory (mechanism F of ``scripts/palmer_pdi_tools.py``).
* ``provenance``: the record of one division's PDSI, read back from a NetCDF file.
* ``calibration``: whether a calendar month of the calibration period has a zero that the weighting would divide by.

usage, from the repository root:
    uv run --isolated --no-project --python 3.13 --with climate-indices==3.4.1 \\
        python intercomparison/studies/palmer-worked-examples/worked_examples.py

Writes ``docs/research/reference-papers/palmer-worked-examples.json`` and refuses any build other than that release.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import xarray as xr

import climate_indices
from climate_indices.drought import _palmer_pdi, palmer
from climate_indices.provenance import read_provenance, software_identity, with_source
from climate_indices.xarray_adapter import palmer_pdsi

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests/fixture/palmer"
RECORD = ROOT / "docs/research/reference-papers/palmer-worked-examples.json"
RELEASE = "3.4.1"
COMMIT = "e27bcd9a876d152bc6275bd92c6f976d0b40edc4"  # tag v3.4.1; a later checkout still says 3.4.1
START, CALIBRATION = 1895, (1931, 1990)
DIVISION = "0101"
Z = (-2.0, -1.0, -1.3, -2.0, 3.0, 3.0)
PADDING = 6  # months of zero before Z, which complete the year and leave the recursion at zero


def _tools() -> ModuleType:
    path = ROOT / "scripts/palmer_pdi_tools.py"
    spec = importlib.util.spec_from_file_location("palmer_pdi_tools", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def end_of_record_overwrite() -> dict[str, Any]:
    """PDSI of each month before the final write, after it with the old rule, and in the library."""
    old: Any = _tools().build_pdi_variant(("F",))
    before: list[np.ndarray] = []
    finish = old._finish_up

    def record_then_finish(state: Any) -> None:
        before.append(state.pdsi.copy())
        finish(state)

    old._finish_up = record_then_finish
    slope, intercept = (1.0 - 0.897) / (1.0 / 3.0), 0.897 / (1.0 / 3.0)
    factors = (slope, intercept, slope, intercept)
    z = np.concatenate([np.zeros(PADDING), Z]).reshape(1, 12, 1)
    after = old.calculate(z, old.PdiDurationFactors(*factors)).pdsi
    current = _palmer_pdi.calculate(z, _palmer_pdi.PdiDurationFactors(*factors)).pdsi
    columns = [np.asarray(x).reshape(-1)[PADDING:] for x in (before[0], after, current)]
    return {
        "months_of_zero_before": PADDING,
        "months": [
            {
                "month": month,
                "z": z_value,
                "pdsi_before_final_write": round(float(first), 6),
                "pdsi_old_rule": round(float(second), 6),
                "pdsi_library": round(float(third), 6),
            }
            for month, (z_value, first, second, third) in enumerate(zip(Z, *columns, strict=True), start=1)
        ],
    }


def _source(name: str) -> xr.DataArray:
    """A committed series of the division, labeled only with what the fixture's own record supports."""
    path = FIXTURE / DIVISION / f"{name}.npy"
    values = np.load(path)
    time = xr.date_range(f"{START}-01-01", periods=values.size, freq="MS")
    return with_source(
        xr.DataArray(values, dims="time", coords={"time": time}, name=name, attrs={"units": "inches"}),
        uri=path,
        dataset_id="climate_indices/tests/fixture/palmer",
        version=json.loads((FIXTURE / "provenance.json").read_text())["fixture_version"],
        checksum={"algorithm": "sha256", "value": hashlib.sha256(path.read_bytes()).hexdigest(), "object": "file"},
    )


def _awc() -> dict[str, float]:
    return json.loads((FIXTURE.parent / "palmer_awc.json").read_text())


def provenance_record() -> dict[str, Any]:
    """The record of the PDSI of one division, after a NetCDF file was written and opened again."""
    indices = palmer_pdsi(
        _source("precips"),
        _source("pet"),
        float(_awc()[DIVISION]),
        calibration_year_initial=CALIBRATION[0],
        calibration_year_final=CALIBRATION[1],
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "palmer.nc"
        indices.to_netcdf(path, engine="scipy")
        with xr.open_dataset(path, engine="scipy") as reopened:
            record = read_provenance(reopened["pdsi"])
    if record is None or record != read_provenance(indices["pdsi"]):
        raise RuntimeError("the provenance record changed in the NetCDF round trip")
    return record


def calibration_zeros() -> dict[str, Any]:
    """Zeros of moisture supply (P + L) and of the mean absolute departure, by calendar month and division."""
    awc = _awc()
    divisions = sorted(path.name for path in FIXTURE.iterdir() if path.is_dir())
    precips, pet = (
        np.stack([np.load(FIXTURE / d / f"{name}.npy") for d in divisions], axis=1)[:, :, None]
        for name in ("precips", "pet")
    )
    capacity = np.array([[float(awc[d])] for d in divisions])
    prepared = palmer._initialize_prepared(precips, pet, capacity, START, *CALIBRATION, spatial_time_major=True)
    palmer._calc_water_balances(prepared)
    palmer._calc_cafec_coefficients(prepared)
    palmer._calc_zindex_factors(prepared)
    departure, _ = palmer._calc_k_prime_and_dbar(prepared)
    supply = prepared.psum + prepared.tlsum
    if not (np.isfinite(supply).all() and np.isfinite(departure).all()):
        raise RuntimeError("the moisture supply or the mean departure is not finite")
    month, division = np.unravel_index(prepared.psum.argmin(), prepared.psum.shape)
    return {
        "calibration_years": list(CALIBRATION),
        "divisions": len(divisions),
        "calendar_months": int(supply.size),
        "zero_supply": int((supply == 0).sum()),
        "zero_mean_departure": int((departure == 0).sum()),
        "smallest_supply_sum_in": round(float(supply.min()), 4),
        "smallest_mean_departure_in": round(float(departure.min()), 4),
        "smallest_precipitation_sum": {
            "inches": round(float(prepared.psum.min()), 4),
            "division": divisions[division],
            "calendar_month": int(month) + 1,
        },
    }


def document() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "release": climate_indices.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "end_of_record_overwrite": end_of_record_overwrite(),
        "calibration": calibration_zeros(),
        "provenance": provenance_record(),
    }


def main() -> int:
    software = software_identity()
    installed = (software["version"], software["git_commit"], software["git_dirty"])
    if installed != (RELEASE, COMMIT, False):
        raise SystemExit(f"the record is of a clean build of {RELEASE} ({COMMIT}); installed: {installed}")
    RECORD.write_text(json.dumps(document(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
