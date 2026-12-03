"""Verify and prepare the T4 nClimGrid input tier (REFIMPL-10 follow-up, issue 1721).

The tier is nClimGrid-Monthly precipitation (``prcp``, mm) and mean temperature (``tavg``, degrees C),
January 1981 through December 2024, on the cells that are finite in the 1981-01 precipitation
field (selection rule in ``docs/research/reference-papers/inputs.md``). A tier holds inputs only:
no zero replacement, no unit conversion.

NCEI appends to and revises the period-of-record objects in place and the bucket is unversioned,
so a raw-file digest pins one retrieval that may become unobtainable. The tier content digest
does not depend on appended months or on the NetCDF's chunking and compression: it is the SHA-256 of

* the window's time (int64 ns since the epoch), latitude and longitude (float64) coordinates,
* then ``prcp`` and ``tavg`` as little-endian float32 in (time, lat, lon) C order, masked cells
  and every other non-finite value written as one canonical quiet NaN.

It hashes the decoded values: a copy that stores the coordinates at another precision, or ``-0.0``
where another has ``0.0``, has a different digest.

Usage:
    python intercomparison/t4_nclimgrid.py verify  --prcp nclimgrid_prcp.nc --tavg nclimgrid_tavg.nc
    python intercomparison/t4_nclimgrid.py prepare --prcp nclimgrid_prcp.nc --tavg nclimgrid_tavg.nc [--out tier.nc]

``verify`` checks the raw files against ``inputs/t4/sources.json``. A new download may not
match any recorded retrieval. ``prepare`` applies the selection rule, prints the counts and the
content digest, and checks it against ``inputs/t4/provenance.json``. Both exit 1 on a mismatch.
With ``--out``, ``prepare`` publishes the NetCDF only after it verifies the digest.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import zlib
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import h5netcdf  # type: ignore[import-untyped]
import numpy as np
import xarray as xr

T4_DIR = Path(__file__).resolve().parent / "inputs" / "t4"
SOURCES_PATH = T4_DIR / "sources.json"
PROVENANCE_PATH = T4_DIR / "provenance.json"

START, END = "1981-01-01", "2024-12-31"
TIER_SHAPE = (528, 596, 1385)
UNITS = {"prcp": "millimeter", "tavg": "degree_Celsius"}
DIMS = ("time", "lat", "lon")
SLAB_MONTHS = 12
CANONICAL_NAN = np.array([np.nan], dtype="<f4")


def raw_identity(path: Path) -> dict[str, str | int]:
    """Size, SHA-256 and S3-style (base64 big-endian) CRC32 of a file, in one pass."""
    sha, crc, size = hashlib.sha256(), 0, 0
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 24):
            sha.update(chunk)
            crc = zlib.crc32(chunk, crc)
            size += len(chunk)
    return {
        "size": size,
        "sha256": sha.hexdigest(),
        "crc32": base64.b64encode(crc.to_bytes(4, "big")).decode(),
    }


def _window(stack: ExitStack, path: Path, name: str) -> xr.DataArray:
    """The variable over the tier window, dimensions (time, lat, lon), still lazy; ``stack`` closes the file."""
    da = stack.enter_context(xr.open_dataset(path))[name]
    if set(da.dims) != set(DIMS):
        raise SystemExit(f"{path}: {name} has dims {da.dims}, expected {DIMS}")
    units = da.attrs.get("units")
    if not isinstance(units, str) or units != UNITS[name]:
        raise SystemExit(f"{path}: {name} has units {units!r}, expected {UNITS[name]!r}")
    return da.transpose(*DIMS).sel(time=slice(START, END))


def land_mask(prcp: xr.DataArray) -> np.ndarray:
    """Cells finite in the first precipitation time step (the T4 selection rule)."""
    if prcp.sizes["time"] == 0:
        raise SystemExit("no time steps in the 1981-2024 window")
    mask: np.ndarray = np.isfinite(prcp.isel(time=0).to_numpy())
    return mask


def slabs(da: xr.DataArray, mask: np.ndarray) -> Iterator[np.ndarray]:
    """Masked float32 slabs of ``SLAB_MONTHS`` months; masked cells are NaN."""
    for start in range(0, da.sizes["time"], SLAB_MONTHS):
        values = da.isel(time=slice(start, start + SLAB_MONTHS)).values.astype("<f4")
        yield np.where(mask & np.isfinite(values), values, CANONICAL_NAN[0]).astype("<f4")


def tier_summary(prcp_path: Path, tavg_path: Path, *, staged: Path | None = None) -> dict[str, object]:
    """Summarize the tier and optionally stage the same slabs in a NetCDF file."""
    with ExitStack() as stack:
        prcp, tavg = _window(stack, prcp_path, "prcp"), _window(stack, tavg_path, "tavg")
        for coordinate in DIMS:
            if not np.array_equal(prcp[coordinate].values, tavg[coordinate].values):
                raise SystemExit(f"prcp and tavg differ in {coordinate} over the window")
        mask = land_mask(prcp)
        digest = hashlib.sha256()
        digest.update(prcp["time"].values.astype("datetime64[ns]").astype("<i8").tobytes())
        digest.update(prcp["lat"].values.astype("<f8").tobytes())
        digest.update(prcp["lon"].values.astype("<f8").tobytes())
        writer = None
        if staged is not None:
            attrs = {
                "history": "reduced and modified from NOAA nClimGrid-Monthly (DOI 10.7289/V5SX6B56); not original NOAA data"
            }
            coords = {name: prcp[name].variable for name in DIMS}
            xr.Dataset(coords=coords, attrs=attrs).to_netcdf(staged, engine="h5netcdf")
            writer = stack.enter_context(h5netcdf.File(staged, "a"))
        zeros = 0
        for name, da in (("prcp", prcp), ("tavg", tavg)):
            var = None
            if writer is not None:
                var = writer.create_variable(name, DIMS, dtype="<f4", fillvalue=CANONICAL_NAN[0])
                var.attrs["units"] = UNITS[name]
            for start, slab in enumerate(slabs(da, mask)):
                digest.update(slab.tobytes())
                if name == "prcp":
                    zeros += int((slab == 0).sum())
                if var is not None:
                    offset = start * SLAB_MONTHS
                    var[offset : offset + len(slab)] = slab
        return {
            "months": prcp.sizes["time"],
            "lat": prcp.sizes["lat"],
            "lon": prcp.sizes["lon"],
            "land_cells": int(mask.sum()),
            "zero_land_cell_months": zeros,
            "content_sha256": digest.hexdigest(),
        }


def _verify(args: argparse.Namespace) -> int:
    try:
        recorded = json.loads(SOURCES_PATH.read_text())["files"]
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"{SOURCES_PATH}: cannot read the source records: {error}") from error
    failures = 0
    for key, path in (("prcp", args.prcp), ("tavg", args.tavg)):
        found = raw_identity(path)
        match = next(
            (r for r in recorded[key]["retrievals"] if all(found[f] == r[f] for f in ("size", "sha256", "crc32"))),
            None,
        )
        failures += match is None
        print(f"{key}: {'matches retrieval ' + match['label'] if match else 'MISMATCH'} {found}")
    return int(failures > 0)


def _prepare(args: argparse.Namespace) -> int:
    out: Path | None = args.out
    if out is not None and (
        out.exists() or out.is_symlink() or out.resolve() in {args.prcp.resolve(), args.tavg.resolve()}
    ):
        raise SystemExit(f"{out}: refusing to overwrite an existing file or an input")
    try:
        expected = json.loads(PROVENANCE_PATH.read_text())["checksum_sha256"]
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"{PROVENANCE_PATH}: cannot read the tier checksum: {error}") from error
    with ExitStack() as stack:
        staged = None
        if out is not None:
            directory = stack.enter_context(TemporaryDirectory(dir=out.parent, prefix=".t4-"))
            staged = Path(directory) / "tier.nc"
        summary = tier_summary(args.prcp, args.tavg, staged=staged)
        for key, value in summary.items():
            print(f"{key}: {value}")
        shape = (summary["months"], summary["lat"], summary["lon"])
        if shape != TIER_SHAPE:
            print(f"tier shape MISMATCH: expected {TIER_SHAPE}, found {shape}", file=sys.stderr)
            return 1
        if summary["content_sha256"] != expected:
            print(f"content digest MISMATCH: recorded {expected}", file=sys.stderr)
            return 1
        print("content digest matches inputs/t4/provenance.json")
        if out is not None and staged is not None:
            # A hard link publishes the complete file without replacing a concurrent output.
            try:
                os.link(staged, out)
            except FileExistsError:
                raise SystemExit(f"{out}: refusing to overwrite an existing file or an input") from None
            except OSError as error:
                raise SystemExit(f"{out}: cannot publish the tier with a hard link: {error}") from error
            print(f"wrote: {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the ``verify`` or ``prepare`` command of the T4 tier CLI.

    Args:
        argv: Arguments after the program name; ``None`` reads ``sys.argv``.

    Returns:
        The exit status of the command: 0 on success, 1 on a checksum mismatch.

    Raises:
        SystemExit: On a usage error, or an input or output that cannot be used.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("verify", _verify), ("prepare", _prepare)):
        command = sub.add_parser(name)
        command.add_argument("--prcp", type=Path, required=True)
        command.add_argument("--tavg", type=Path, required=True)
        if name == "prepare":
            command.add_argument("--out", type=Path)
        command.set_defaults(func=func)
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.func
    try:
        return handler(args)
    except OSError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    sys.exit(main())
