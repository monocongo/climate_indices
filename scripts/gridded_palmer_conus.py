"""Gridded CONUS Palmer demonstration on the T4 nClimGrid tier (REFIMPL-37, issue 1639).

The choices this script runs with are pre-registered in
``docs/research/reference-papers/gridded-palmer-conus.md``. Inputs come from
``prototype_gridded_scpdsi.py prepare --stride 1``; the per-cell scPDSI driver is that script's too.

Usage:
    python scripts/gridded_palmer_conus.py run       --npz full.npz --prcp P.nc --tavg T.nc --out-dir RUN
    python scripts/gridded_palmer_conus.py divisions --npz full.npz --out-dir RUN --shapefile Z.shp.zip --out D.json
    python scripts/gridded_palmer_conus.py parity    --npz full.npz --out P.json
    python scripts/gridded_palmer_conus.py compare   --run-a A --run-b B --npz-a A.npz --npz-b B.npz --out C.json
    python scripts/gridded_palmer_conus.py extract   --npz full.npz --out-dir RUN --shapefile Z.shp.zip --out M.npz
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import sys
import tempfile
import time
import zipfile
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from functools import partial
from itertools import product
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "intercomparison")]

from climate_indices import _native_backend, provenance  # noqa: E402
from climate_indices.drought import palmer  # noqa: E402
from climate_indices.exceptions import ConvergenceError, InsufficientDataError  # noqa: E402
from scripts import prototype_gridded_scpdsi as prototype  # noqa: E402

STANDARD = ("pdsi", "phdi", "pmdi", "zindex")
SELF_CALIBRATED = ("scpdsi", "scphdi", "scpmdi", "sczindex")
START_YEAR, END_YEAR = prototype.START_YEAR, prototype.END_YEAR
BLOCK_CELLS = 20_000
ZARR_CHUNKS = (528, 100, 100)
PARITY_STRIDE = 100
NCLIMGRID_DOI, AWC_DOI = "10.7289/V5SX6B56", "10.5066/P9TI3IS8"
# the pre-registered soil raster, the USGS gNATSGO available water capacity
USGS_AWC_SHA256 = "d31bca9a73a3bd5cd68c8a769e35bf1948d17cb58e56e10dad5f1b71c91bf2b5"
DIVISION_POLYGONS_SHA256 = "edcfadfd390f41eafb8cd4e112d3ead7444a25e505f43fa29107f0c64516aeb3"
PALMER_KERNELS = (
    "palmer_water_balance",
    "palmer_k_prime",
    "palmer_raw_zindex",
    "palmer_pdi",
    "palmer_wells",
    "scpdsi_duration_factors",
)
# nClimDiv fixtures start in January 1895 and end in December 2022
NCLIMDIV = ROOT / "tests" / "fixture" / "nclimdiv"
NCLIMDIV_START_YEAR, COMPARE_END_YEAR = 1895, 2022
# Hash the file digests in STANDARD order, then divisions.json, to bind names and row order.
NCLIMDIV_ORDERED_SHA256 = "244bd26a3deae10df54296b880b3b7b9d443be068a4dca53e965041688363f2c"

# how many of the largest differences a comparison lists, and the absolute sizes it counts differences at
LARGEST = 20
THRESHOLDS = (0.005, 0.5, 1.0)
# the month of the drought map, Figure 1 of the specifications
MAP_MONTH = "2012-07"

Failures = list[tuple[int, str, str]]


def standard_palmer(precip: np.ndarray, pet: np.ndarray, awc: np.ndarray) -> tuple[np.ndarray, Failures]:
    """``pdsi()`` over ``(time, cells)``, a spatial block of :data:`BLOCK_CELLS` at a time."""
    outputs = np.full((len(STANDARD), *precip.shape), np.nan)
    infinite = np.logical_or(np.isinf(precip).any(axis=0), np.isinf(pet).any(axis=0))
    usable = np.isfinite(awc) & ~infinite
    failures: Failures = [
        (int(cell), "MissingAwc", "no available water capacity for this cell")
        for cell in np.flatnonzero(~np.isfinite(awc))
    ]
    failures += [
        (int(cell), "InfiniteClimateInput", "precipitation or PET contains infinity")
        for cell in np.flatnonzero(np.isfinite(awc) & infinite)
    ]
    cells = np.flatnonzero(usable)
    for start in range(0, cells.size, BLOCK_CELLS):
        block = cells[start : start + BLOCK_CELLS]
        with np.errstate(all="ignore"):
            *series, _ = palmer.pdsi(
                precip[:, block, np.newaxis],
                pet[:, block, np.newaxis],
                awc[block, np.newaxis],
                START_YEAR,
                START_YEAR,
                END_YEAR,
                spatial_time_major=True,
            )
        for index, values in enumerate(series):
            outputs[index][:, block] = values[:, :, 0]
        failures += [
            (int(cell), "NotCalibrated", "pdsi() returned no value for this cell")
            for cell in block[np.isnan(series[0][:, :, 0]).all(axis=0)]
        ]
    return outputs, sorted(failures)


def cell_indices(axis: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Where each of ``values`` sits on a grid axis of either order; every value must be on the axis."""
    order = np.argsort(axis)
    found = order[np.minimum(np.searchsorted(axis, values, sorter=order), axis.size - 1)]
    if not np.array_equal(axis[found], values):
        raise ValueError("the prepared cells are not on the supplied grid")
    return found


def _write(store: Path, name: str, values: np.ndarray, coords: dict[str, Any], attrs: dict[str, str]) -> None:
    dims = ("time", "lat", "lon")[-values.ndim :]
    chunks = tuple(min(chunk, size) for chunk, size in zip(ZARR_CHUNKS[-values.ndim :], values.shape, strict=True))
    units = {"pet": "inch", "awc": "inch"}.get(name, "1")
    dataset = xr.Dataset(
        {name: (dims, values, {**attrs, "units": units})}, coords={dim: coords[dim] for dim in dims}, attrs=attrs
    )
    dataset.to_zarr(store, mode="a" if store.exists() else "w", consolidated=False, encoding={name: {"chunks": chunks}})


def _digests(values: np.ndarray) -> dict[str, str]:
    """Digests of the land-cell values as computed (float64) and as stored (float32)."""
    series = values.reshape(1, -1, values.shape[-1])
    return {"sha256_float64": prototype._digest(series), "sha256_float32": prototype._digest(series.astype(np.float32))}


def _read_prepared(
    npz: Path, *names: str, allow_unchecked: bool = False
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The named arrays of a ``prepare`` output and its provenance, each array checked against its recorded checksum.

    ``allow_unchecked`` accepts a file without checksums, as ``prepare`` wrote before A4; any that are recorded
    are still checked.
    """
    with np.load(npz) as data:
        inputs = json.loads(str(data["provenance"]))
        digests = inputs.get("arrays_sha256", {})
        arrays = {}
        for name in names:
            values = data[name]
            if (digests or not allow_unchecked) and digests.get(name) != prototype.prepared_array_digest(values):
                raise SystemExit(f"{npz}: prepared {name} checksum mismatch; rerun prepare")
            arrays[name] = values
    return arrays, inputs


def _months() -> np.ndarray:
    return np.arange(f"{START_YEAR}-01", f"{END_YEAR + 1}-01", dtype="datetime64[M]").astype("datetime64[ns]")


def _require_native() -> ModuleType:
    native = _native_backend.kernels(palmer._native, *PALMER_KERNELS)
    if native is None:
        raise SystemExit("missing Rust Palmer kernels; build the current Rust extension")
    with np.errstate(all="ignore"):
        if not _native_backend.policy_allows():
            raise SystemExit("the floating-point reporting policy keeps palmer off the Rust kernels")
    return native


def _identity() -> dict[str, Any]:
    """The code, lock file and environment that produced a record."""
    native = palmer._native
    return {
        "software": provenance.software_identity(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "native_extension": None if native is None else getattr(native, "__version__", "unknown"),
        },
        "uv_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
    }


def _failure_record(lat: np.ndarray, lon: np.ndarray, awc: np.ndarray, failures: Failures) -> dict[str, Any]:
    return {
        "cells": [
            {
                "lat": float(lat[cell]),
                "lon": float(lon[cell]),
                "awc_inches": float(awc[cell]) if np.isfinite(awc[cell]) else None,
                "reason": reason,
                "message": message,
            }
            for cell, reason, message in failures
        ],
        "bins": prototype.failure_bins(lat, lon, [cell for cell, _, _ in failures]),
    }


def run_suite(
    npz: Path,
    grid_lat: np.ndarray,
    grid_lon: np.ndarray,
    out_dir: Path,
    tier: dict[str, Any],
    workers: int,
    mode: str = "process",
) -> dict[str, Any]:
    """Compute the Palmer suite for the prepared cells and write the grid, failures and manifest.

    Args:
        npz: The ``prepare`` output: ``(time, cells)`` precipitation and PET in inches, AWC in
            inches, and the cells' latitudes and longitudes.
        grid_lat: The grid's latitudes, in either order.
        grid_lon: The grid's longitudes.
        out_dir: A directory that does not exist yet.
        tier: The identity of the input tier, copied into the manifest.
        workers: Pool size for the per-cell ``scpdsi()`` driver.
        mode: The driver mode of ``prototype_gridded_scpdsi.run_grid``.

    Returns:
        The manifest, as written to ``out_dir/manifest.json``.
    """
    began = time.perf_counter()
    arrays, inputs = _read_prepared(npz, "precip", "pet", "awc", "lat", "lon")
    precip, pet, awc = arrays["precip"], arrays["pet"], arrays["awc"]
    lat, lon = arrays["lat"], arrays["lon"]
    rows, cols = cell_indices(grid_lat, lat), cell_indices(grid_lon, lon)
    # S8707: the operator's own --out-dir; it must not exist yet, so a run never writes into an earlier one.
    out_dir.mkdir(parents=True)  # NOSONAR (S8707)
    store = out_dir / "palmer.zarr"
    coords = {"time": _months(), "lat": grid_lat, "lon": grid_lon}
    attrs = provenance.provenance_attributes(
        index="Palmer",
        implementation="scripts.gridded_palmer_conus.run_suite",
        interface="python",
        parameters={
            "data_start_year": START_YEAR,
            "calibration_year_initial": START_YEAR,
            "calibration_year_final": END_YEAR,
            "pet": "Thornthwaite",
            "input_tier": tier,
        },
        # each array names the source file it was prepared from; PET was computed from tavg
        inputs={
            role: provenance.with_source(
                xr.DataArray(values, dims=("time", "cell")[-values.ndim :]),
                doi=doi,
                checksum={"algorithm": "sha256", "value": inputs[key]["sha256"], "object": "source file"},
            )
            for role, values, key, doi in (
                ("precipitation", precip, "prcp", NCLIMGRID_DOI),
                ("pet", pet, "tavg", NCLIMGRID_DOI),
                ("awc", awc, "usgs_awc", AWC_DOI),
            )
        },
    )
    attrs[provenance.VERSION_ATTR] = provenance.software_identity()["version"]
    attrs["history"] = f"derived and modified from NOAA nClimGrid-Monthly (DOI {NCLIMGRID_DOI}); not original NOAA data"
    outputs: dict[str, dict[str, str]] = {}
    failures: dict[str, Failures] = {}
    seconds: dict[str, float] = {}

    def write(name: str, values: np.ndarray) -> None:
        grid = np.full((*values.shape[:-1], grid_lat.size, grid_lon.size), np.nan, dtype=np.float32)
        grid[..., rows, cols] = values
        _write(store, name, grid, coords, attrs)
        outputs[name] = _digests(values)

    write("awc", awc)
    write("pet", pet)
    drivers: tuple[tuple[str, tuple[str, ...], Callable[[], tuple[np.ndarray, Failures]]], ...] = (
        ("pdsi", STANDARD, lambda: standard_palmer(precip, pet, awc)),
        ("scpdsi", SELF_CALIBRATED, lambda: prototype.run_grid(precip, pet, awc, mode, workers)),
    )
    for family, names, driver in drivers:
        start = time.perf_counter()
        block, failures[family] = driver()
        seconds[family] = time.perf_counter() - start
        for name, index in zip(names, range(len(block)), strict=True):
            write(name, block[index])
        del block

    records = {family: _failure_record(lat, lon, awc, found) for family, found in failures.items()}
    (out_dir / "failures.json").write_text(json.dumps(records, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    manifest = {
        **_identity(),
        "tier": tier,
        "inputs": inputs,
        "calibration_years": [START_YEAR, END_YEAR],
        "driver": {"mode": mode, "workers": workers},
        "cells": int(awc.size),
        "outputs": outputs,
        "failures": {family: dict(Counter(reason for _, reason, _ in found)) for family, found in failures.items()},
        "seconds": {**seconds, "total": time.perf_counter() - began},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def run(npz: Path, prcp_path: Path, tavg_path: Path, out_dir: Path, workers: int) -> None:
    """Verify the inputs against the pinned T4 tier, then :func:`run_suite` on the full grid."""
    import t4_nclimgrid as tier  # type: ignore[import-not-found]

    _require_native()
    with np.load(npz) as data:
        prepared = json.loads(str(data["provenance"]))
    if prepared["stride"] != 1 or prepared["cells"] != prototype.FULL_GRID_CELLS:
        raise SystemExit(f"{npz}: not the full grid; prepare it with --stride 1")
    if prepared["usgs_awc"]["sha256"] != USGS_AWC_SHA256:
        raise SystemExit(f"{npz}: the AWC raster is not the pre-registered gNATSGO file")
    for key, path in (("prcp", prcp_path), ("tavg", tavg_path)):
        if tier.raw_identity(path) != prepared[key]:
            raise SystemExit(f"{path}: not the file {npz} was prepared from")
    summary = tier.tier_summary(prcp_path, tavg_path)
    expected = json.loads(tier.PROVENANCE_PATH.read_text())["checksum_sha256"]
    if summary["content_sha256"] != expected:
        raise SystemExit(f"content digest MISMATCH: recorded {expected}, found {summary['content_sha256']}")
    with ExitStack() as stack:
        prcp = tier._window(stack, prcp_path, "prcp")
        grid_lat, grid_lon = prcp["lat"].values, prcp["lon"].values
    manifest = run_suite(npz, grid_lat, grid_lon, out_dir, summary, workers)
    print(json.dumps(manifest, indent=2))


def assign_divisions(lat: np.ndarray, lon: np.ndarray, polygons: Sequence[Any]) -> tuple[np.ndarray, int]:
    """The index of the polygon holding each cell centre, -1 for none, and how many cells fall in two or more."""
    import shapely

    labels = np.full(lat.size, -1)
    hits = np.zeros(lat.size, dtype=int)
    for index, polygon in enumerate(polygons):
        west, south, east, north = polygon.bounds
        near = np.flatnonzero((lon >= west) & (lon <= east) & (lat >= south) & (lat <= north))
        shapely.prepare(polygon)
        inside = near[shapely.contains_xy(polygon, lon[near], lat[near])]
        hits[inside] += 1
        labels[inside[labels[inside] < 0]] = index
    return labels, int((hits > 1).sum())


def division_means(values: np.ndarray, labels: np.ndarray, weights: np.ndarray, divisions: int) -> np.ndarray:
    """Weighted mean of ``(time, cells)`` per division, over each month's finite cells; ``(time, divisions)``.

    ``values`` may be float32; each month is widened to float64 on its own, so no copy of the whole period is made.
    """
    means = np.full((values.shape[0], divisions), np.nan)
    assigned = labels >= 0
    labels, weights = labels[assigned], weights[assigned]
    for month, series in enumerate(values):
        row = series[assigned].astype(np.float64)
        finite = np.isfinite(row)
        total = np.bincount(labels[finite], weights[finite], divisions)
        summed = np.bincount(labels[finite], weights[finite] * row[finite], divisions)
        np.divide(summed, total, out=means[month], where=total > 0)
    return means


def agreement(grid: np.ndarray, reference: np.ndarray) -> dict[str, float | int | None]:
    """The pre-registered measures of two monthly series over their finite pairs."""
    both = np.isfinite(grid) & np.isfinite(reference)
    a, b = grid[both], reference[both]
    difference = a - b
    correlated = a.size > 1 and np.ptp(a) > 0 and np.ptp(b) > 0
    return {
        "months": int(a.size),
        "median_abs_difference": float(np.median(np.abs(difference))) if a.size else None,
        "mean_difference": float(difference.mean()) if a.size else None,
        "share_within_0_5": float((np.abs(difference) <= 0.5).mean()) if a.size else None,
        "pearson_r": float(np.corrcoef(a, b)[0, 1]) if correlated else None,
    }


def _across(per_division: Sequence[dict[str, float | int | None]]) -> dict[str, dict[str, float | int]]:
    summary = {}
    for measure in ("median_abs_difference", "mean_difference", "share_within_0_5", "pearson_r"):
        found = np.array([record[measure] for record in per_division if record[measure] is not None], dtype=float)
        if found.size:
            quantiles = np.quantile(found, [0, 0.1, 0.5, 0.9, 1]).tolist()
            summary[measure] = dict(zip(("min", "p10", "median", "p90", "max"), quantiles, strict=True))
            summary[measure]["divisions"] = int(found.size)
    return summary


def _division_polygons(shapefile_zip: Path, codes: Sequence[str]) -> list[Any]:
    import shapefile  # type: ignore[import-untyped]
    from shapely.geometry import shape

    with zipfile.ZipFile(shapefile_zip) as archive:
        parts = {}
        for suffix in ("shp", "dbf", "shx"):
            matches = [name for name in archive.namelist() if name.endswith(f".{suffix}")]
            if len(matches) != 1:
                raise SystemExit(f"{shapefile_zip}: expected one .{suffix} member")
            parts[suffix] = io.BytesIO(archive.read(matches[0]))
    found = {}
    with shapefile.Reader(shp=parts["shp"], dbf=parts["dbf"], shx=parts["shx"]) as reader:
        for record, geometry in zip(reader.records(), reader.shapes(), strict=True):
            if geometry is None:
                raise SystemExit(f"{shapefile_zip}: missing geometry for division {record['CLIMDIV']}")
            found[f"{record['CLIMDIV']:04d}"] = shape(dict(geometry.__geo_interface__))
    missing = sorted(set(codes) - set(found))
    if missing:
        raise SystemExit(f"{shapefile_zip}: no polygon for divisions {missing}")
    return [found[code] for code in codes]


def _run_inputs(
    npz: Path, out_dir: Path, *, allow_unchecked: bool = False
) -> tuple[bytes, dict[str, Any], dict[str, np.ndarray]]:
    """A run's manifest, as bytes and parsed, and the land-cell ``lat`` and ``lon`` of ``npz``, once ``npz`` is shown to hold the run's inputs."""
    arrays, inputs = _read_prepared(npz, "lat", "lon", allow_unchecked=allow_unchecked)
    try:
        manifest = (out_dir / "manifest.json").read_bytes()
    except FileNotFoundError:
        raise SystemExit(f"{out_dir}: no manifest.json; the run did not finish") from None
    run_record = json.loads(manifest)
    if run_record["inputs"] != inputs:
        raise SystemExit(f"{npz}: not the inputs of the run in {out_dir}")
    return manifest, run_record, arrays


def _open_store(run_dir: Path) -> xr.Dataset:
    """The Zarr store that ``run`` wrote into ``run_dir``."""
    return xr.open_zarr(run_dir / "palmer.zarr", consolidated=False)


def _stored_land_values(
    grid: xr.Dataset, name: str, lat: np.ndarray, lon: np.ndarray, run_record: dict[str, Any], out_dir: Path
) -> np.ndarray:
    """The stored land-cell values of ``name``, in the order of ``lat`` and ``lon``, once they match the manifest.

    Only the land cells are read, and every month is hashed before the caller uses any of them.
    """
    rows = xr.DataArray(cell_indices(grid["lat"].values, lat), dims="cell")
    cols = xr.DataArray(cell_indices(grid["lon"].values, lon), dims="cell")
    values = grid[name].isel(lat=rows, lon=cols).values
    if prototype._digest(values.reshape(1, -1, values.shape[-1])) != run_record["outputs"][name]["sha256_float32"]:
        raise SystemExit(f"{out_dir}: grid values checksum mismatch for {name}")
    return values


def _require_prepared_used(npz: Path, name: str, values: np.ndarray, run_record: dict[str, Any]) -> None:
    """Refuse prepared ``values`` of ``name`` whose ``float64`` digest is not the one in the run's manifest."""
    if prototype._digest(values.reshape(1, -1, values.shape[-1])) != run_record["outputs"][name]["sha256_float64"]:
        raise SystemExit(f"{npz}: prepared {name} is not what the run used")


def _nclimdiv_reference() -> tuple[dict[str, Path], list[str], str]:
    """The fixture's files by series name, its division codes in file order, and the checksum a record cites.

    Stops unless the fixture is the pinned one, in this order.
    """
    reference_files = {name: NCLIMDIV / f"{name}.npy" for name in STANDARD}
    digests = [hashlib.sha256(path.read_bytes()).hexdigest() for path in reference_files.values()]
    code_bytes = (NCLIMDIV / "divisions.json").read_bytes()
    ordered = "".join(digests) + hashlib.sha256(code_bytes).hexdigest()
    if hashlib.sha256(ordered.encode()).hexdigest() != NCLIMDIV_ORDERED_SHA256:
        raise SystemExit(f"{NCLIMDIV}: reference fixture checksum mismatch")
    return reference_files, json.loads(code_bytes), hashlib.sha256("".join(sorted(digests)).encode()).hexdigest()


def divisions(npz: Path, out_dir: Path, shapefile_zip: Path, out: Path) -> None:
    """Aggregate the grid to the 344 climate divisions and compare with the nClimDiv fixture."""
    import t4_nclimgrid as tier  # type: ignore[import-not-found]

    manifest, run_record, cells = _run_inputs(npz, out_dir)
    lat, lon = cells["lat"], cells["lon"]
    shapefile_identity = tier.raw_identity(shapefile_zip)
    if shapefile_identity["sha256"] != DIVISION_POLYGONS_SHA256:
        raise SystemExit(f"{shapefile_zip}: shapefile checksum mismatch")
    reference_files, codes, reference_checksum = _nclimdiv_reference()
    labels, shared = assign_divisions(lat, lon, _division_polygons(shapefile_zip, codes))
    cells_per_division = np.bincount(labels[labels >= 0], minlength=len(codes))
    months = 12 * (COMPARE_END_YEAR - START_YEAR + 1)
    offset = 12 * (START_YEAR - NCLIMDIV_START_YEAR)
    summary: dict[str, Any] = {}
    per_division: dict[str, Any] = {}
    with _open_store(out_dir) as grid:
        if not np.array_equal(grid["time"].values, _months()):
            raise SystemExit(f"{out_dir}: grid months do not match the study period")
        for names in (STANDARD, SELF_CALIBRATED):
            for name, reference_name in zip(names, STANDARD, strict=True):
                values = _stored_land_values(grid, name, lat, lon, run_record, out_dir)
                means = division_means(values[:months], labels, np.cos(np.radians(lat)), len(codes))
                del values
                reference = np.load(reference_files[reference_name])[:, offset : offset + months]
                records = [agreement(means[:, i], reference[i]) for i in range(len(codes))]
                summary[name] = _across(records)
                per_division[name] = dict(zip(codes, records, strict=True))
    record = {
        **_identity(),
        "run_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "period": [f"{START_YEAR}-01", f"{COMPARE_END_YEAR}-12"],
        "calibration_years": [START_YEAR, END_YEAR],
        "shapefile": shapefile_identity,
        "nclimdiv_checksum_sha256": reference_checksum,
        "cells": {"land": int(lat.size), "assigned": int((labels >= 0).sum()), "in_two_or_more": shared},
        "cells_per_division": dict(zip(codes, cells_per_division.tolist(), strict=True)),
        "divisions_without_cells": [code for code, count in zip(codes, cells_per_division, strict=True) if not count],
        "summary_across_divisions": summary,
        "per_division": per_division,
    }
    # S8707: the operator's own --out path.
    out.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8")  # NOSONAR (S8707)
    print(json.dumps({key: record[key] for key in ("cells", "divisions_without_cells", "summary_across_divisions")}))


def _ordered(values: np.ndarray) -> np.ndarray:
    """Floats as unsigned integers that rise with the float, so two of them differ by their count of representable steps."""
    unsigned = np.uint32 if values.dtype == np.float32 else np.uint64
    bits = (values + values.dtype.type(0)).view(unsigned)  # adding zero turns -0.0 into 0.0
    top = unsigned(1) << unsigned(8 * bits.itemsize - 1)
    # a negative float counts down from zero by its magnitude, so the value below 0.0 is one step away
    return np.where(bits & top, top - (bits & (top - unsigned(1))), bits | top).astype(np.uint64)


def _top_differences(
    candidates: list[tuple[float, int, int, float, float]],
    difference: np.ndarray,
    month: int,
    a: np.ndarray,
    b: np.ndarray,
) -> None:
    """Fold one month's largest differences into ``candidates``, which stay the :data:`LARGEST` of all, largest first."""
    found = np.flatnonzero(difference > 0)
    if found.size > LARGEST:
        found = found[np.argpartition(-difference[found], LARGEST - 1)[:LARGEST]]
    candidates += [(float(difference[cell]), month, int(cell), float(a[cell]), float(b[cell])) for cell in found]
    candidates.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))
    del candidates[LARGEST:]


def cell_differences(a: np.ndarray, b: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> dict[str, Any]:
    """How ``(time, cells)`` or ``(cells,)`` arrays ``a`` and ``b`` of one dtype differ, one time step at a time.

    Differences are of the stored values, in ``float64``. ``at_least`` counts finite pairs that differ by at
    least each of :data:`THRESHOLDS` in absolute value; ``one_ulp`` and ``more_than_one_ulp`` count them by the
    number of representable values between the two, which separates a last-bit difference from a larger one.

    Values are compared as numbers: ``-0.0`` equals ``0.0``, and two NaNs of different bit patterns agree. A
    difference of bits only is in the digests of the caller's record (``digest_equal``), not in these counts.
    """
    steps = a.reshape(-1, a.shape[-1])
    others = b.reshape(-1, b.shape[-1])
    timed = a.ndim > 1
    months = _months()
    counts = dict.fromkeys(
        (
            "compared",
            "differing",
            "nan_position_mismatches",
            "sign_mismatches",
            "infinity_mismatches",
            "one_ulp",
            "more_than_one_ulp",
        ),
        0,
    )
    at_least = dict.fromkeys((str(size) for size in THRESHOLDS), 0)
    worst_abs = worst_relative = 0.0
    worst_ulp = 0
    largest: list[tuple[float, int, int, float, float]] = []
    for month, (x, y) in enumerate(zip(steps, others, strict=True)):
        nan_x, nan_y = np.isnan(x), np.isnan(y)
        finite = np.isfinite(x) & np.isfinite(y)
        counts["nan_position_mismatches"] += int((nan_x != nan_y).sum())
        counts["infinity_mismatches"] += int((~nan_x & ~nan_y & ~finite & (x != y)).sum())
        counts["differing"] += int((nan_x != nan_y).sum() + (~nan_x & ~nan_y & (x != y)).sum())
        counts["compared"] += int(finite.sum())
        counts["sign_mismatches"] += int((np.sign(x[finite]) != np.sign(y[finite])).sum())
        wide_x, wide_y = x.astype(np.float64), y.astype(np.float64)
        # subtract only finite pairs: inf - inf is an invalid value, which warns
        difference = np.abs(np.subtract(wide_x, wide_y, out=np.zeros_like(wide_x), where=finite))
        larger = np.maximum(np.abs(wide_x), np.abs(wide_y))
        if difference.any():
            worst_abs = max(worst_abs, float(difference.max()))
            positive = difference > 0
            worst_relative = max(worst_relative, float((difference[positive] / larger[positive]).max()))
            ulps = np.where(positive, np.maximum(_ordered(x), _ordered(y)) - np.minimum(_ordered(x), _ordered(y)), 0)
            worst_ulp = max(worst_ulp, int(ulps.max()))
            counts["one_ulp"] += int((ulps == 1).sum())
            counts["more_than_one_ulp"] += int((ulps > 1).sum())
            for size in THRESHOLDS:
                at_least[str(size)] += int((difference >= size).sum())
            _top_differences(largest, difference, month, x, y)
    return {
        **counts,
        "at_least": at_least,
        "max_ulp_distance": worst_ulp,
        "max_abs_difference": worst_abs,
        "max_relative_difference": worst_relative,
        "largest": [
            {
                "lat": float(lat[cell]),
                "lon": float(lon[cell]),
                "month": str(months[month])[:7] if timed else None,
                "a": first,
                "b": second,
                "abs_difference": size,
            }
            for size, month, cell, first, second in largest
        ],
    }


def _failure_cells(run_dir: Path, run_record: dict[str, Any]) -> tuple[bytes, dict[str, set[tuple[float, float, str]]]]:
    """A run's failure list, as bytes and as cells by family, once it holds what the run's manifest counts."""
    raw = (run_dir / "failures.json").read_bytes()
    found = json.loads(raw)
    counts = {family: dict(Counter(cell["reason"] for cell in listed["cells"])) for family, listed in found.items()}
    if counts != run_record["failures"]:
        raise SystemExit(f"{run_dir}: failures.json does not hold the failures its manifest counts")
    return raw, {
        family: {(cell["lat"], cell["lon"], cell["reason"]) for cell in listed["cells"]}
        for family, listed in found.items()
    }


def compare(run_a: Path, run_b: Path, npz_a: Path, npz_b: Path, out: Path) -> None:
    """Compare two runs of the suite cell by cell, and the prepared inputs each was computed from.

    Each store is checked against its own manifest before any of its values is used, and so are the prepared
    PET and AWC, which the manifest holds ``float64`` digests of. No manifest has a digest of precipitation, so
    a prepared file without array checksums is taken at its word for it. The record separates differences
    already in the prepared ``float64`` inputs from differences in the stored outputs. Each failure list must hold
    the counts per class that its manifest records; which cells failed also shows in the stores' NaN positions.

    Only the land cells of the prepared file are read from each store, as the manifests' digests cover only
    those; the ocean cells of a store are neither read nor compared.
    """
    # the first runs and the A2 and A3 ``prepare`` wrote no array checksums
    manifest_a, record_a, cells_a = _run_inputs(npz_a, run_a, allow_unchecked=True)
    manifest_b, record_b, cells_b = _run_inputs(npz_b, run_b, allow_unchecked=True)
    lat, lon = cells_a["lat"], cells_a["lon"]
    if not (np.array_equal(lat, cells_b["lat"]) and np.array_equal(lon, cells_b["lon"])):
        raise SystemExit(f"{npz_a} and {npz_b} are not the same cells")
    stored: dict[str, Any] = {}
    with (
        _open_store(run_a) as grid_a,
        _open_store(run_b) as grid_b,
    ):
        for run, grid in ((run_a, grid_a), (run_b, grid_b)):
            if not np.array_equal(grid["time"].values, _months()):
                raise SystemExit(f"{run}: grid months do not match the study period")
        for name in (*STANDARD, *SELF_CALIBRATED, "pet", "awc"):
            values_a = _stored_land_values(grid_a, name, lat, lon, record_a, run_a)
            values_b = _stored_land_values(grid_b, name, lat, lon, record_b, run_b)
            stored[name] = {
                "digests_equal": {
                    kind: record_a["outputs"][name][kind] == record_b["outputs"][name][kind]
                    for kind in ("sha256_float64", "sha256_float32")
                },
                **cell_differences(values_a, values_b, lat, lon),
            }
            del values_a, values_b
    prepared: dict[str, Any] = {}
    for name in ("precip", "pet", "awc"):
        values_a = _read_prepared(npz_a, name, allow_unchecked=True)[0][name]
        values_b = _read_prepared(npz_b, name, allow_unchecked=True)[0][name]
        if name != "precip":  # the run stored PET and AWC, so its manifest holds their float64 digests
            for npz, values, run_record in ((npz_a, values_a, record_a), (npz_b, values_b, record_b)):
                _require_prepared_used(npz, name, values, run_record)
        digests = {side: prototype.prepared_array_digest(values) for side, values in (("a", values_a), ("b", values_b))}
        prepared[name] = {
            "sha256": digests,
            "digest_equal": digests["a"] == digests["b"],
            **cell_differences(values_a, values_b, lat, lon),
        }
        del values_a, values_b
    failures_a, failures_b = _failure_cells(run_a, record_a), _failure_cells(run_b, record_b)
    failures: dict[str, Any] = {"bytes_equal": failures_a[0] == failures_b[0]}
    for family in sorted(failures_a[1] | failures_b[1]):
        found_a, found_b = failures_a[1].get(family, set()), failures_b[1].get(family, set())
        failures[family] = {
            "equal": found_a == found_b,
            "count_a": len(found_a),
            "count_b": len(found_b),
            "only_in_a": sorted(found_a - found_b),
            "only_in_b": sorted(found_b - found_a),
        }
    sources = ("prcp", "tavg", "usgs_awc")
    record = {
        **_identity(),
        "runs": {
            side: {
                "directory": run.name,
                "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                "failures_sha256": hashlib.sha256(failed[0]).hexdigest(),
                "software": manifest_record["software"],
                "environment": manifest_record["environment"],
                "uv_lock_sha256": manifest_record.get("uv_lock_sha256"),
                "prepared_checksums_recorded": "arrays_sha256" in manifest_record["inputs"],
                "tier": manifest_record["tier"],
                "seconds": manifest_record["seconds"],
            }
            for side, run, manifest, failed, manifest_record in (
                ("a", run_a, manifest_a, failures_a, record_a),
                ("b", run_b, manifest_b, failures_b, record_b),
            )
        },
        "same_source_files": all(record_a["inputs"][key] == record_b["inputs"][key] for key in sources),
        "same_tier": record_a["tier"] == record_b["tier"],
        "cells": int(lat.size),
        "stored_outputs": stored,
        "prepared_inputs": prepared,
        "failures": failures,
    }
    _replace_when_complete(
        out, lambda path: path.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    )
    summary = {
        section: {
            name: {key: found[key] for key in ("differing", "max_abs_difference")} for name, found in measures.items()
        }
        for section, measures in (("stored_outputs", stored), ("prepared_inputs", prepared))
    }
    print(json.dumps({**summary, "failures": failures}, indent=1))


def _replace_when_complete(out: Path, write: Callable[[Path], object]) -> None:
    """Run ``write`` on a file in a temporary directory beside ``out`` and move it over ``out`` once it is complete.

    ``out`` can be a committed record that a rerun replaces; an interrupted write must not leave it truncated.
    Each call stages in a directory of its own, so two writes of one ``out`` never share a file.
    """
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}.") as staging:
        temporary = Path(staging) / out.name
        write(temporary)
        # S8707: the operator's own --out path.
        temporary.replace(out)  # NOSONAR (S8707)


def _write_npz(out: Path, arrays: dict[str, np.ndarray]) -> None:
    """``np.savez_compressed`` with a fixed timestamp, so a rerun writes the same bytes."""

    def write(path: Path) -> None:
        with zipfile.ZipFile(path, "w") as archive:
            for name, values in arrays.items():
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, values, allow_pickle=False)
                member = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
                archive.writestr(member, buffer.getvalue(), compress_type=zipfile.ZIP_DEFLATED)

    _replace_when_complete(out, write)


def extract(npz: Path, out_dir: Path, shapefile_zip: Path, out: Path) -> None:
    """Write the one month of PDSI that the drought-month figure maps, with the division of every cell.

    The stores are 7.4 GiB; this file is a few MiB, so the figures can be drawn from a clone.
    """
    import t4_nclimgrid as tier  # type: ignore[import-not-found]

    manifest, run_record, cells = _run_inputs(npz, out_dir, allow_unchecked=True)
    lat, lon = cells["lat"], cells["lon"]
    shapefile_identity = tier.raw_identity(shapefile_zip)
    if shapefile_identity["sha256"] != DIVISION_POLYGONS_SHA256:
        raise SystemExit(f"{shapefile_zip}: shapefile checksum mismatch")
    _, codes, _ = _nclimdiv_reference()
    labels, _ = assign_divisions(lat, lon, _division_polygons(shapefile_zip, codes))
    months = _months()
    with _open_store(out_dir) as grid:
        if not np.array_equal(grid["time"].values, months):
            raise SystemExit(f"{out_dir}: grid months do not match the study period")
        # the digest covers every month of the land cells, so the month is read from verified values
        land = _stored_land_values(grid, "pdsi", lat, lon, run_record, out_dir)
        month = int(np.flatnonzero(months == np.datetime64(f"{MAP_MONTH}-01", "ns"))[0])
        rows, cols = cell_indices(grid["lat"].values, lat), cell_indices(grid["lon"].values, lon)
        pdsi = np.full((grid["lat"].size, grid["lon"].size), np.nan, dtype=np.float32)
        pdsi[rows, cols] = land[month]
        if not np.array_equal(pdsi, grid["pdsi"].isel(time=month).values, equal_nan=True):
            raise SystemExit(f"{out_dir}: pdsi is not NaN off the land cells")
        axes = {"lat": grid["lat"].values, "lon": grid["lon"].values}
    division = np.full(pdsi.shape, -1, dtype=np.int16)
    division[rows, cols] = labels
    _write_npz(
        out,
        {
            **axes,
            "pdsi": pdsi,
            "division": division,
            "codes": np.array(codes),
            "month": np.array(MAP_MONTH),
            "run_manifest_sha256": np.array(hashlib.sha256(manifest).hexdigest()),
            "shapefile_sha256": np.array(shapefile_identity["sha256"]),
        },
    )
    print(json.dumps({"month": MAP_MONTH, "land": int(np.isfinite(pdsi).sum()), "bytes": out.stat().st_size}))


def _outcome(call: Callable[[], Any]) -> tuple[np.ndarray | None, str | None]:
    try:
        *series, params = call()
    except (ConvergenceError, InsufficientDataError, ValueError) as error:
        return None, type(error).__name__
    return (None, "AllMissing") if params is None else (np.array(series), None)


def _accumulate(totals: dict[str, dict[str, Any]], names: Sequence[str], rust: np.ndarray, python: np.ndarray) -> None:
    """Fold one cell's Rust-versus-Python differences into the running per-output totals."""
    for name, a, b in zip(names, rust, python, strict=True):
        finite = np.isfinite(a) & np.isfinite(b)
        total = totals[name]
        if finite.any():
            worst = float(np.abs(a[finite] - b[finite]).max())
            total["max_abs_difference"] = max(total["max_abs_difference"], worst)
        total["nan_mismatches"] += int((np.isnan(a) != np.isnan(b)).sum())
        total["sign_mismatches"] += int((np.sign(a[finite]) != np.sign(b[finite])).sum())
        total["infinity_mismatches"] += int(((np.isinf(a) | np.isinf(b)) & (a != b)).sum())
        total["finite_pairs"] += int(finite.sum())


def parity_sample(npz: Path, stride: int = PARITY_STRIDE) -> dict[str, Any]:
    """Run every ``stride``-th cell with a finite AWC on the Rust and the Python path and compare."""
    if stride < 1:
        raise SystemExit(f"--stride must be at least 1, not {stride}")
    native = _require_native()
    arrays, inputs = _read_prepared(npz, "precip", "pet", "awc", "lat", "lon")
    precip, pet, awc = arrays["precip"], arrays["pet"], arrays["awc"]
    if precip.dtype != np.float64 or pet.dtype != np.float64:
        raise SystemExit("parity needs float64 precipitation and PET for Rust dispatch")
    cells = [cell for cell in range(0, awc.size, stride) if np.isfinite(awc[cell])]
    if not cells:
        raise SystemExit("parity sampled no cells with finite AWC")
    counts: dict[str, int | float] = {
        "max_abs_difference": 0.0,
        "nan_mismatches": 0,
        "sign_mismatches": 0,
        "infinity_mismatches": 0,
        "finite_pairs": 0,
    }
    totals = {name: counts.copy() for name in (*STANDARD, *SELF_CALIBRATED)}
    mismatches: list[dict[str, Any]] = []
    both_failed: Counter[str] = Counter()
    for cell, (family, names) in product(cells, (("pdsi", STANDARD), ("scpdsi", SELF_CALIBRATED))):
        series = (precip[:, cell].copy(), pet[:, cell].copy(), float(awc[cell]))
        call = partial(getattr(palmer, family), *series, START_YEAR, START_YEAR, END_YEAR)
        # the kernels do not implement NumPy's floating-point reporting policies
        with np.errstate(all="ignore"):
            rust, rust_error = _outcome(call)
            try:
                palmer._native = None
                python, python_error = _outcome(call)
            finally:
                palmer._native = native
        if rust is None or python is None:
            if rust_error != python_error:
                mismatches.append({"cell": cell, "family": family, "rust": rust_error, "python": python_error})
            else:
                both_failed[f"{family}:{rust_error}"] += 1
            continue
        _accumulate(totals=totals, names=names, rust=rust, python=python)
    return {
        "stride": stride,
        "cells": len(cells),
        **_identity(),
        "inputs": inputs,
        "calibration_years": [START_YEAR, END_YEAR],
        "outputs": totals,
        "outcome_mismatches": mismatches,
        "failed_on_both_paths": dict(both_failed),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    r = commands.add_parser("run")
    for name in ("--npz", "--prcp", "--tavg", "--out-dir"):
        r.add_argument(name, type=Path, required=True)
    r.add_argument("--workers", type=int, default=10)
    d = commands.add_parser("divisions")
    for name in ("--npz", "--out-dir", "--shapefile", "--out"):
        d.add_argument(name, type=Path, required=True)
    p = commands.add_parser("parity")
    for name in ("--npz", "--out"):
        p.add_argument(name, type=Path, required=True)
    p.add_argument("--stride", type=int, default=PARITY_STRIDE)
    c = commands.add_parser("compare")
    for name in ("--run-a", "--run-b", "--npz-a", "--npz-b", "--out"):
        c.add_argument(name, type=Path, required=True)
    e = commands.add_parser("extract")
    for name in ("--npz", "--out-dir", "--shapefile", "--out"):
        e.add_argument(name, type=Path, required=True)
    args = parser.parse_args(argv)
    prototype._quiet()
    if args.command == "run":
        run(args.npz, args.prcp, args.tavg, args.out_dir, args.workers)
    elif args.command == "divisions":
        divisions(args.npz, args.out_dir, args.shapefile, args.out)
    elif args.command == "compare":
        compare(args.run_a, args.run_b, args.npz_a, args.npz_b, args.out)
    elif args.command == "extract":
        extract(args.npz, args.out_dir, args.shapefile, args.out)
    else:
        record = parity_sample(args.npz, args.stride)
        # S8707: the operator's own --out path.
        args.out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")  # NOSONAR (S8707)
        print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
