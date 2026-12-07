"""Select and rebuild the T3 global CRU TS sample (REFIMPL-10 follow-up, issue 1720).

The subset ``T3/global-sample`` is CRU TS 4.09 monthly precipitation (``pre``, mm/month) and FAO-56
Penman-Monteith potential evapotranspiration (``pet``, mm/day), January 1901 through December 2024,
at up to 200 cells of 0.5 degrees in each of five aridity strata. The selection rule is in
``docs/research/reference-papers/inputs.md``; this script applies it and changes nothing in it.
A tier holds inputs only: the stored values keep the distributed units.

Use the download and verification commands in the T3 rebuild instructions in
``docs/research/reference-papers/inputs.md``. The script opens the NetCDF files without
checking their source digests. Use only files you have verified against ``inputs/t3/sources.json``.

Usage:
    python intercomparison/t3_global_sample.py select  --pre PRE.nc --pet PET.nc
    python intercomparison/t3_global_sample.py prepare --pre PRE.nc --pet PET.nc [--out tier.nc]

``select`` writes ``inputs/t3/selection.json``: the selected cells, and the eligible cell count and
area of each stratum, from which a global figure takes its weights. It refuses to run once that
file exists. ``prepare`` applies the rule again, requires the result to equal ``selection.json``,
extracts the selected cells and checks the tier content digest against ``inputs/t3/provenance.json``;
it exits 1 on either mismatch and publishes ``--out`` only after both match.

The digest is the SHA-256 of the selected cells' latitudes and then longitudes (little-endian
float64), then ``pre`` and then ``pet`` as little-endian float32 in (cell, time) C order. Cells are
in selection order: the strata from hyper-arid to humid, each in hash rank order. The digest does
not depend on the NetCDF's chunking or compression. The months are not hashed; both commands require
exactly 1901-01 through 2024-12.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

import numpy as np
import xarray as xr

T3_DIR = Path(__file__).resolve().parent / "inputs" / "t3"
SELECTION_PATH = T3_DIR / "selection.json"
PROVENANCE_PATH = T3_DIR / "provenance.json"

SEED = 1612
CAP = 200
STRATA = ("hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid")
LOWER_BOUNDS = (0.05, 0.20, 0.50, 0.65)  # aridity at which each stratum after the first starts
UNITS = {"pre": "mm/month", "pet": "mm/day"}
DIMS = ("time", "lat", "lon")
MONTHS = np.arange("1901-01", "2025-01", dtype="datetime64[M]")
DAYS = ((MONTHS + 1).astype("datetime64[D]") - MONTHS.astype("datetime64[D]")).astype(np.int64)
WINDOW = slice((1981 - 1901) * 12, (2011 - 1901) * 12)  # 1981-2010
CELL_DEGREES = 0.5
EARTH_RADIUS_KM = 6371.0088  # IUGG mean radius


class Grid(NamedTuple):
    time: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    pre: np.ndarray  # (time, lat, lon)
    pet: np.ndarray


def _check_variable(path: Path, dataset: xr.Dataset, name: str) -> None:
    """Raise SystemExit unless ``name`` has the required dimensions, units, months and 0.5 degree grid."""
    if name not in dataset or set(dataset[name].dims) != set(DIMS):
        raise SystemExit(f"{path}: expected a variable {name} with dimensions {DIMS}")
    units = dataset[name].attrs.get("units")
    if units != UNITS[name]:
        raise SystemExit(f"{path}: {name} has units {units!r}, expected {UNITS[name]!r}")
    time = dataset["time"].values
    if not np.issubdtype(time.dtype, np.datetime64):
        raise SystemExit(f"{path}: the time axis must contain decoded Gregorian dates")
    if not np.array_equal(time.astype("datetime64[M]"), MONTHS):
        raise SystemExit(f"{path}: the time axis is not every month 1901-01 through 2024-12")
    for coordinate in ("lat", "lon"):
        if not np.allclose(np.diff(dataset[coordinate].values), CELL_DEGREES, rtol=0, atol=1e-6):
            raise SystemExit(f"{path}: {coordinate} is not an ascending 0.5 degree grid")
    if np.abs(dataset["lon"].values).max() > 180:
        raise SystemExit(f"{path}: longitude must run from -180 to 180")


def load_grid(pre_path: Path, pet_path: Path) -> Grid:
    """Read both variables, requiring the distributed units, months and 0.5 degree grid.

    Args:
        pre_path: NetCDF file holding ``pre``.
        pet_path: NetCDF file holding ``pet``.

    Returns:
        The shared coordinates and both (time, lat, lon) arrays.

    Raises:
        SystemExit: If a variable, its units, the months or the grid is not as required.
    """
    arrays: dict[str, xr.DataArray] = {}
    for name, path in (("pre", pre_path), ("pet", pet_path)):
        with xr.open_dataset(path) as dataset:
            _check_variable(path, dataset, name)
            # ponytail: both full grids are held in memory (about 6 GB peak); read by latitude slab if that stops fitting
            arrays[name] = dataset[name].transpose(*DIMS).load()
    pre, pet = arrays["pre"], arrays["pet"]
    for coordinate in ("lat", "lon"):
        if not np.array_equal(pre[coordinate].values, pet[coordinate].values):
            raise SystemExit(f"pre and pet differ in {coordinate}")
    return Grid(pre["time"].values, pre["lat"].values, pre["lon"].values, pre.values, pet.values)


def aridity_ratio(pre: np.ndarray, pet: np.ndarray) -> np.ndarray:
    """1981-2010 precipitation over 1981-2010 PET, NaN where a cell is not eligible.

    Both arrays have the 1,488 months first. PET is in mm per day and is weighted by the days of each
    month. A cell is eligible when every month of both is finite and its 1981-2010 PET is above zero.

    Args:
        pre: Precipitation in mm per month.
        pet: Potential evapotranspiration in mm per day, same shape as ``pre``.

    Returns:
        The aridity ratio of each cell, with the time axis removed.
    """
    finite = np.isfinite(pre).all(axis=0) & np.isfinite(pet).all(axis=0)
    days = DAYS[WINDOW].reshape(-1, *[1] * (pet.ndim - 1))
    rain = pre[WINDOW].sum(axis=0, dtype=np.float64)
    demand = (pet[WINDOW] * days).sum(axis=0, dtype=np.float64)
    ratio = np.full(finite.shape, np.nan)
    np.divide(rain, demand, out=ratio, where=finite & (demand > 0))
    return ratio


def stratum_index(ratio: np.ndarray) -> np.ndarray:
    """Position in ``STRATA``, or -1 for NaN. A threshold value belongs to the wetter stratum.

    Args:
        ratio: Aridity ratios of any shape.

    Returns:
        An integer array of the same shape.
    """
    index: np.ndarray = np.where(np.isnan(ratio), -1, np.searchsorted(LOWER_BOUNDS, ratio, side="right"))
    return index


def _cell_name(lat: float, lon: float) -> str:
    return f"{lat:.2f}:{lon:.2f}"


def hash_key(lat: float, lon: float) -> str:
    """The rank key of a cell: SHA-256 of ``1612:<lat>:<lon>`` at two decimals.

    Args:
        lat: Latitude of the cell centre in degrees north.
        lon: Longitude of the cell centre in degrees east.

    Returns:
        The hexadecimal digest.
    """
    return hashlib.sha256(f"{SEED}:{_cell_name(lat, lon)}".encode("ascii")).hexdigest()


def cell_area_km2(lat: np.ndarray) -> np.ndarray:
    """Area on a sphere of one 0.5 degree cell centred on each latitude.

    Args:
        lat: Latitudes of cell centres in degrees north.

    Returns:
        Areas in km2, as float64.
    """
    lat = np.asarray(lat, dtype=np.float64)  # CRU TS stores float32
    south, north = np.radians(lat - CELL_DEGREES / 2), np.radians(lat + CELL_DEGREES / 2)
    area: np.ndarray = EARTH_RADIUS_KM**2 * math.radians(CELL_DEGREES) * (np.sin(north) - np.sin(south))
    return area


def select_cells(pre: np.ndarray, pet: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> dict[str, Any]:
    """Apply the T3 selection rule to (time, lat, lon) grids and return the selection record.

    Args:
        pre: Precipitation in mm per month.
        pet: Potential evapotranspiration in mm per day.
        lat: Latitudes of the grid's cell centres.
        lon: Longitudes of the grid's cell centres.

    Returns:
        The rule's constants, the statistics of each stratum and its selected cells in rank order.
    """
    index = stratum_index(aridity_ratio(pre, pet))
    area = cell_area_km2(lat)
    strata: dict[str, dict[str, float]] = {}
    cells: dict[str, list[str]] = {}
    for number, name in enumerate(STRATA):
        rows, columns = np.nonzero(index == number)
        eligible = [(float(lat[i]), float(lon[j])) for i, j in zip(rows, columns, strict=True)]
        ranked = sorted(eligible, key=lambda cell: hash_key(*cell))[:CAP]
        cells[name] = [_cell_name(*cell) for cell in ranked]
        strata[name] = {
            "eligible_cells": len(eligible),
            "eligible_area_km2": round(float(area[rows].sum()), 1),
            "selected_cells": len(ranked),
        }
    return {
        "rule": "docs/research/reference-papers/inputs.md, T3: global CRU TS",
        "seed": SEED,
        "cap_per_stratum": CAP,
        "earth_radius_km": EARTH_RADIUS_KM,
        "strata": strata,
        "cells": cells,
    }


def extract(cells: dict[str, list[str]], grid: Grid) -> xr.Dataset:
    """The ``cells`` that ``select_cells`` gave for ``grid`` as a (cell, time) dataset, in that order.

    Args:
        cells: Cell names of each stratum, as in a selection record.
        grid: The grids the cells were selected from.

    Returns:
        ``pre`` and ``pet`` as float32, with ``time``, ``lat``, ``lon`` and ``stratum`` coordinates.
    """
    lat_at = {f"{value:.2f}": i for i, value in enumerate(grid.lat)}
    lon_at = {f"{value:.2f}": i for i, value in enumerate(grid.lon)}
    strata = [name for name, members in cells.items() for _ in members]
    pairs = [cell.split(":") for members in cells.values() for cell in members]
    rows = np.array([lat_at[lat] for lat, _ in pairs], dtype=int)
    columns = np.array([lon_at[lon] for _, lon in pairs], dtype=int)
    values = {
        name: (("cell", "time"), series[:, rows, columns].T.astype("<f4"), {"units": UNITS[name]})
        for name, series in (("pre", grid.pre), ("pet", grid.pet))
    }
    coords = {
        "time": grid.time,
        "lat": ("cell", grid.lat[rows]),
        "lon": ("cell", grid.lon[columns]),
        "stratum": ("cell", strata),
    }
    history = (
        "cells of T3/global-sample extracted from CRU TS 4.09, Climatic Research Unit (University of East Anglia) "
        "and Met Office (Open Government Licence v3; https://doi.org/10.1038/s41597-020-0453-3)"
    )
    return xr.Dataset(values, coords, attrs={"history": history})


def content_digest(tier: xr.Dataset) -> str:
    """SHA-256 of the extracted coordinates and values, as defined in the module docstring.

    Args:
        tier: A dataset from ``extract``.

    Returns:
        The hexadecimal digest.
    """
    digest = hashlib.sha256()
    for name, dtype in (("lat", "<f8"), ("lon", "<f8"), ("pre", "<f4"), ("pet", "<f4")):
        digest.update(np.ascontiguousarray(tier[name].values, dtype=dtype).tobytes())
    return digest.hexdigest()


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"{path}: cannot read the record: {error}") from error


def _select(args: argparse.Namespace) -> int:
    if SELECTION_PATH.exists():
        raise SystemExit(f"{SELECTION_PATH}: cells are already selected; a later retrieval does not select again")
    grid = load_grid(args.pre, args.pet)
    selection = select_cells(grid.pre, grid.pet, grid.lat, grid.lon)
    for name, stats in selection["strata"].items():
        print(f"{name}: {stats}")
    SELECTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=SELECTION_PATH.parent, prefix=".t3-") as directory:
        staged = Path(directory) / SELECTION_PATH.name
        staged.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
        os.link(staged, SELECTION_PATH)  # atomic, and fails if a selection already exists
    return 0


def _publish(tier: xr.Dataset, out: Path) -> None:
    with TemporaryDirectory(dir=out.parent, prefix=".t3-") as directory:
        staged = Path(directory) / "tier.nc"
        tier.to_netcdf(staged, engine="h5netcdf")
        # A hard link publishes the complete file without replacing a concurrent output.
        try:
            os.link(staged, out)
        except FileExistsError:
            raise SystemExit(f"{out}: refusing to overwrite an existing file") from None
        except OSError as error:
            raise SystemExit(f"{out}: cannot publish the tier with a hard link: {error}") from error


def _prepare(args: argparse.Namespace) -> int:
    out: Path | None = args.out
    if out is not None:
        if out.exists() or out.is_symlink():
            raise SystemExit(f"{out}: refusing to overwrite an existing file")
        if not (out.parent.is_dir() and os.access(out.parent, os.W_OK)):
            raise SystemExit(f"{out.parent}: not a writable directory")
    recorded = _read_json(SELECTION_PATH)
    provenance = _read_json(PROVENANCE_PATH)
    expected = provenance.get("checksum_sha256") if isinstance(provenance, dict) else None
    if not isinstance(expected, str):
        raise SystemExit(f"{PROVENANCE_PATH}: no tier checksum")
    grid = load_grid(args.pre, args.pet)
    selection = select_cells(grid.pre, grid.pet, grid.lat, grid.lon)
    if selection != recorded:
        print(f"selection MISMATCH: the rule gives a different record from {SELECTION_PATH}", file=sys.stderr)
        return 1
    print("selection matches inputs/t3/selection.json")
    tier = extract(selection["cells"], grid)
    digest = content_digest(tier)
    print(f"cells: {tier.sizes['cell']}\ncontent_sha256: {digest}")
    if digest != expected:
        print(f"content digest MISMATCH: recorded {expected}", file=sys.stderr)
        return 1
    print("content digest matches inputs/t3/provenance.json")
    if out is not None:
        _publish(tier, out)
        print(f"wrote: {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the ``select`` or ``prepare`` command of the T3 global sample CLI.

    Args:
        argv: Arguments after the program name; ``None`` reads ``sys.argv``.

    Returns:
        The exit status of the command: 0 on success, 1 on a selection or content digest mismatch.

    Raises:
        SystemExit: On a usage error, or an input or output that cannot be used.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("select", _select), ("prepare", _prepare)):
        command = sub.add_parser(name)
        command.add_argument("--pre", type=Path, required=True)
        command.add_argument("--pet", type=Path, required=True)
        if name == "prepare":
            command.add_argument("--out", type=Path)
        command.set_defaults(func=func)
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.func
    try:
        return handler(args)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    sys.exit(main())
