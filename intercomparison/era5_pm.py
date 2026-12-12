"""Build the ERA5 Penman-Monteith meteorology subsets ``T1b/era5-pm`` and ``T3/era5-pm`` (issue 1723).

The rule is in ``docs/research/reference-papers/inputs.md`` under "ERA5 meteorology"; this module applies it
and changes nothing in it. Hourly ERA5 single-level values at a point become daily values for the local mean
solar days 1940-01-03 through 2024-12-31:

    tmax, tmin   K       maximum and minimum of the 24 hourly 2 m temperatures
    d2m          K       mean of the 24 hourly 2 m dewpoints
    sp           Pa      mean of the 24 hourly surface pressures
    ws10         m s-1   mean of the 24 hourly 10 m wind speeds, each from the u and v components
    ssrd         J m-2   sum of the 24 hourly accumulations

A day is local mean solar time, a UTC offset of ``floor(lon / 15 + 0.5)`` hours from the ERA5 node's
longitude. ERA5 accumulates radiation over the hour that ends at its stamp, so the radiation of local day
``d`` is the stamps 01:00 of ``d`` through 00:00 of ``d + 1``.

The tier content digest is the SHA-256 of, for each location in order, the ERA5 node's latitude and
longitude (little-endian float64), then ``tmax``, ``tmin``, ``d2m``, ``sp``, ``ws10`` and ``ssrd`` as
little-endian float32 in day order. Every mean adds the 24 values in time order in float64, so the digest
does not depend on the platform's summation order.

Usage, with CDS credentials in ``~/.cdsapirc`` and the ERA5 licence accepted on the dataset page:

    uv run --with cdsapi==0.7.7 python intercomparison/era5_pm.py fetch --subset t1b --out DIR [--only NAME]
    python intercomparison/era5_pm.py prepare --subset t1b --raw DIR [--out TIER.nc] [--record SOURCES.json]

``fetch`` makes one request per location, for the whole period, and keeps each answer unread as
``DIR/<name>.download``; a file that exists is not requested again, and a cell in ``REQUEST_LATITUDE`` is requested
at that latitude. An answer is a zip holding one NetCDF
with ``valid_time`` (seconds since 1970-01-01), scalar ``latitude`` and ``longitude`` of the node, and the
hourly ``t2m d2m sp u10 v10 ssrd``. The CDS accepts the ``location`` keys ``longitude`` and ``latitude``.

``prepare`` builds the daily series of every location from ``DIR``, prints the nodes and the content
digest, and exits 1 if ``inputs/era5_pm/<subset>/provenance.json`` records another digest. ``--out`` writes
the tier as one NetCDF (location by day), and ``--record`` writes the size, SHA-256 and retrieval time of
each retrieved file, for ``sources.json``, which adds the endpoint, client and request by hand; the committed
``T3`` file condenses the per-file records. Both refuse to overwrite a file. After a digest mismatch ``--out``
writes nothing, but ``--record`` still writes the files and the digest it computed, so the retained files can be
compared with the committed ``sources.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import sys
import zipfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr

INPUTS_DIR = Path(__file__).resolve().parent / "inputs"

FIRST_DAY = np.datetime64("1940-01-03")  # ERA5 has no ssrd for 1940-01-01, which a day east of 22.5 E needs
LAST_DAY = np.datetime64("2024-12-31")
DAILY = ("tmax", "tmin", "d2m", "sp", "ws10", "ssrd")
DATASET = "reanalysis-era5-single-levels-timeseries"
VARIABLES = (
    "2m_temperature",
    "2m_dewpoint_temperature",
    "surface_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "surface_solar_radiation_downwards",
)
HOURLY = ("t2m", "d2m", "sp", "u10", "v10", "ssrd")
HOURLY_UNITS = {"t2m": "K", "d2m": "K", "sp": "Pa", "u10": "m s**-1", "v10": "m s**-1", "ssrd": "J m**-2"}
NODE_SPACING = 0.25
HOUR = "datetime64[h]"
MAX_NETCDF_BYTES = 256 * 2**20  # the NetCDF of a whole-period answer is about 24 MB
REQUEST_DATES = "1940-01-01/2025-01-02"  # the hourly request of the rule: through 2025-01-02 23:00 UTC
DE_BILT = ("KNMI260", 52.10, 5.18)  # KNMI station 260; the rule records that these come from memory
# The CDS twice refused (AccessDenied) the cached result of the request at this cell's centre, -33.25; the
# retained file came from the request at -33.26, the same node. ``t3/sources.json`` ``deviations`` records it.
REQUEST_LATITUDE = {"-33.25:25.75": -33.26}


def utc_offset_hours(lon: float) -> int:
    """Hours from UTC to local mean solar time at a longitude: ``floor(lon / 15 + 0.5)``."""
    return math.floor(lon / 15 + 0.5)


def _sum24(x: np.ndarray) -> np.ndarray:
    """Sum of each row of a (day, 24) array, adding the hours in time order in float64."""
    total = np.zeros(x.shape[0], dtype=np.float64)
    for hour in range(24):
        total += x[:, hour]
    return total


def daily_from_hourly(
    hours: np.ndarray,
    *,
    t2m: np.ndarray,
    d2m: np.ndarray,
    sp: np.ndarray,
    u10: np.ndarray,
    v10: np.ndarray,
    ssrd: np.ndarray,
    lon: float,
) -> dict[str, np.ndarray]:
    """Apply the rule's day construction to one location's hourly series.

    Args:
        hours: UTC stamps as ``datetime64[h]``, one per hour with no gap, covering every local day.
        t2m: Hourly 2 m temperature in K.
        d2m: Hourly 2 m dewpoint in K.
        sp: Hourly surface pressure in Pa.
        u10: Hourly 10 m eastward wind in m s-1.
        v10: Hourly 10 m northward wind in m s-1.
        ssrd: Hourly surface solar radiation downwards in J m-2, accumulated over the hour ending at the stamp.
        lon: Longitude of the ERA5 node in degrees east, from -180 to 180.

    Returns:
        The six daily series of ``DAILY``, each float32 with one value per local day from ``FIRST_DAY`` to
        ``LAST_DAY``.

    Raises:
        SystemExit: If an hour is missing, a value in the local days is not finite, or the series does not cover them.
    """
    hours = np.asarray(hours, dtype=HOUR)
    series = {"t2m": t2m, "d2m": d2m, "sp": sp, "u10": u10, "v10": v10, "ssrd": ssrd}
    if not np.all(np.diff(hours) == np.timedelta64(1, "h")):
        raise SystemExit("the hourly stamps are not consecutive: an hour is missing or repeated")
    for name, values in series.items():
        if len(values) != len(hours):
            raise SystemExit(f"{name}: {len(values)} values for {len(hours)} stamps")
    days = int((LAST_DAY - FIRST_DAY).astype(np.int64)) + 1
    start = int(((FIRST_DAY.astype(HOUR) - np.timedelta64(utc_offset_hours(lon=lon), "h")) - hours[0]).astype(np.int64))
    if start < 0 or start + 1 + 24 * days > len(hours):
        raise SystemExit("the hourly series does not cover every local day from 1940-01-03 to 2024-12-31")

    def block(values: np.ndarray, shift: int = 0) -> np.ndarray:
        used = np.asarray(values, dtype=np.float64)[start + shift : start + shift + 24 * days]
        if not np.all(np.isfinite(used)):
            raise SystemExit(
                "a value in the hours of the local days is not finite"
            )  # the hours outside them are not read
        return used.reshape(days, 24)

    t, u, v = block(values=t2m), block(values=u10), block(values=v10)
    out = {
        "tmax": t.max(axis=1),
        "tmin": t.min(axis=1),
        "d2m": _sum24(x=block(values=d2m)) / 24,
        "sp": _sum24(x=block(values=sp)) / 24,
        "ws10": _sum24(x=np.sqrt(u * u + v * v)) / 24,
        "ssrd": _sum24(x=block(values=ssrd, shift=1)),
    }
    return {name: values.astype(np.float32) for name, values in out.items()}


def content_digest(entries: Iterable[tuple[tuple[float, float], Mapping[str, np.ndarray]]]) -> str:
    """SHA-256 of the nodes and the daily series, as defined in the module docstring.

    Args:
        entries: For each location in order, its ERA5 node as (latitude, longitude) and its
            ``daily_from_hourly`` result.

    Returns:
        The hexadecimal digest.
    """
    digest = hashlib.sha256()
    for node, daily in entries:
        digest.update(np.asarray(node, dtype="<f8").tobytes())
        for name in DAILY:
            digest.update(np.ascontiguousarray(daily[name], dtype="<f4").tobytes())
    return digest.hexdigest()


def t1b_locations() -> list[tuple[str, float, float]]:
    """The five ``T1b/stations``: De Bilt, then the four classes in the order of ``selection.json``."""
    selection = json.loads((INPUTS_DIR / "t1b" / "selection.json").read_text(encoding="utf-8"))
    return [DE_BILT] + [(c["id"], c["latitude"], c["longitude"]) for c in selection["classes"]]


def t3_locations() -> list[tuple[str, float, float]]:
    """The 1,000 ``T3/global-sample`` cells at their centres, in the order of ``selection.json``."""
    selection = json.loads((INPUTS_DIR / "t3" / "selection.json").read_text(encoding="utf-8"))
    cells = [name for stratum in selection["cells"].values() for name in stratum]
    return [(name, float(name.split(":")[0]), float(name.split(":")[1])) for name in cells]


def request(lat: float, lon: float) -> dict[str, object]:
    """The CDS request for one location: all six variables over the whole period, as NetCDF."""
    return {
        "variable": list(VARIABLES),
        "location": {"longitude": lon, "latitude": lat},
        "date": [REQUEST_DATES],
        "data_format": "netcdf",
    }


def stem(name: str) -> str:
    """The file stem of a location: a T3 cell name has a colon."""
    return name.replace(":", "_")


def fetch(locations: Iterable[tuple[str, float, float]], out: Path) -> int:
    """Request, one at a time, every location that has no file in ``out`` yet, keeping each answer as ``<stem>.download``.

    The CDS refuses parallel requests to this dataset: four at once were all rejected with "Maximum number queued
    requests for this dataset has been reached. Please configure your scripts to request data sequentially".

    Args:
        locations: The (name, latitude, longitude) of each location.
        out: The directory of the retrieved files.

    Returns:
        0 when every location has a file.

    Raises:
        SystemExit: On the first request that fails; a rerun continues from the files already kept.
    """
    import cdsapi  # not a dependency of the package: run with ``uv run --with cdsapi==0.7.7``

    # S8707: the operator's own --out directory of retrieved files.
    out.mkdir(parents=True, exist_ok=True)  # NOSONAR (S8707)
    client = cdsapi.Client(progress=False)
    todo = [(name, lat, lon, out / f"{stem(name=name)}.download") for name, lat, lon in locations]
    todo = [entry for entry in todo if not entry[3].exists()]
    for done, (name, lat, lon, target) in enumerate(todo, start=1):
        partial = target.with_suffix(".part")
        try:
            client.retrieve(DATASET, request(lat=REQUEST_LATITUDE.get(name, lat), lon=lon), str(partial))
        except Exception as error:  # the CDS client raises several types; the message names what failed
            raise SystemExit(f"{name}: {error}") from error
        os.replace(partial, target)  # a file under its final name is complete
        print(f"[{done}/{len(todo)}] {name}: {target.stat().st_size} bytes", flush=True)
    return 0


def read_raw(path: Path) -> tuple[float, float, np.ndarray, dict[str, np.ndarray]]:
    """Read one retrieved answer.

    Args:
        path: The ``<name>.download`` file, a zip holding one NetCDF.

    Returns:
        The node's latitude and longitude, the UTC hour stamps as ``datetime64[h]`` and the six hourly series
        of ``HOURLY`` as float32.

    Raises:
        SystemExit: If the file is not a zip archive, the archive is not one NetCDF or the NetCDF is larger than
            ``MAX_NETCDF_BYTES``, the time axis is not whole hours since 1970, or a unit is not the one the rule
            states.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.endswith(".nc")]
            if len(members) != 1 or len(archive.namelist()) != 1:
                raise SystemExit(f"{path}: expected one NetCDF in the archive, found {archive.namelist()}")
            if archive.getinfo(members[0]).file_size > MAX_NETCDF_BYTES:
                raise SystemExit(f"{path}: the NetCDF in the archive is larger than {MAX_NETCDF_BYTES} bytes")
            data = archive.read(members[0])
    except zipfile.BadZipFile as error:
        raise SystemExit(f"{path}: not a zip archive: {error}") from error
    with xr.open_dataset(io.BytesIO(data), engine="h5netcdf", decode_times=False) as dataset:
        stamps = dataset["valid_time"]
        if stamps.attrs.get("units") != "seconds since 1970-01-01" or np.any(stamps.values % 3600):
            raise SystemExit(f"{path}: valid_time is not whole hours in seconds since 1970-01-01")
        hours = stamps.values.astype("datetime64[s]").astype(HOUR)
        for name, unit in HOURLY_UNITS.items():
            if dataset[name].attrs.get("units") != unit:
                raise SystemExit(f"{path}: {name} is in {dataset[name].attrs.get('units')!r}, not {unit!r}")
        series = {name: np.asarray(dataset[name].values, dtype=np.float32) for name in HOURLY}
        return float(dataset["latitude"]), float(dataset["longitude"]), hours, series


def iter_tier(
    locations: Sequence[tuple[str, float, float]], raw: Path
) -> Iterator[tuple[str, tuple[float, float], dict[str, np.ndarray], dict[str, object]]]:
    """Yield (name, node, daily series, file record) for each location from its retrieved file in ``raw``.

    Raises:
        SystemExit: If a location has no file, or the node ERA5 returned is not on the 0.25 degree grid or is not the
            one nearest the location.
    """
    missing = [name for name, _, _ in locations if not (raw / f"{stem(name=name)}.download").exists()]
    if missing:
        raise SystemExit(f"{raw}: {len(missing)} of {len(locations)} locations have no file, the first is {missing[0]}")
    for name, lat, lon in locations:
        path = raw / f"{stem(name=name)}.download"
        node_lat, node_lon, hours, series = read_raw(path=path)
        if not ((node_lat / NODE_SPACING).is_integer() and (node_lon / NODE_SPACING).is_integer()):
            raise SystemExit(f"{path}: node {node_lat}, {node_lon} is not on the {NODE_SPACING} degree ERA5 grid")
        if abs(node_lat - lat) > NODE_SPACING / 2 + 1e-6 or abs(node_lon - lon) > NODE_SPACING / 2 + 1e-6:
            raise SystemExit(f"{path}: node {node_lat}, {node_lon} is not the nearest to {lat}, {lon}")
        daily = daily_from_hourly(hours=hours, lon=node_lon, **series)
        record = {
            "requested_latitude": REQUEST_LATITUDE.get(name, lat),
            "requested_longitude": lon,
            "node_latitude": node_lat,
            "node_longitude": node_lon,
            "size": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "retrieved": datetime.fromtimestamp(path.stat().st_mtime, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        yield name, (node_lat, node_lon), daily, record


def _publish(staged_writer: Callable[[Path], object], out: Path) -> None:
    """Write with ``staged_writer(path)`` next to ``out``, then hard-link the result so nothing is replaced."""
    with TemporaryDirectory(dir=out.parent, prefix=".era5-") as directory:
        staged = Path(directory) / out.name
        staged_writer(staged)
        try:
            # S8707: the operator's own --out or --record; _check_new refused an existing path and a link never replaces one.
            os.link(staged, out)  # NOSONAR (S8707)
        except FileExistsError:
            raise SystemExit(f"{out}: refusing to overwrite an existing file") from None
        except OSError as error:
            raise SystemExit(f"{out}: cannot publish with a hard link: {error}") from error


def _recorded_digest(path: Path) -> str | None:
    """The tier digest in a ``provenance.json``, or ``None`` when there is no record yet."""
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"{path}: cannot read the record: {error}") from error
    digest = record.get("checksum_sha256") if isinstance(record, dict) else None
    if not (isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)):
        raise SystemExit(f"{path}: no valid tier checksum")
    return digest


def _check_new(path: Path | None) -> None:
    if path is not None and (path.exists() or path.is_symlink() or not os.access(path.parent, os.W_OK)):
        raise SystemExit(f"{path}: refusing to overwrite a file, or its directory is not writable")


def _prepare(args: argparse.Namespace) -> int:
    locations = _subset(name=args.subset)
    if args.out is not None and args.record is not None and args.out.resolve() == args.record.resolve():
        raise SystemExit(f"{args.out}: --out and --record are the same path")
    for path in (args.out, args.record):
        _check_new(path=path)
    provenance_path = INPUTS_DIR / "era5_pm" / args.subset / "provenance.json"
    expected = _recorded_digest(path=provenance_path)
    names: list[str] = []
    nodes: list[tuple[float, float]] = []
    kept: list[Mapping[str, np.ndarray]] = []
    files: dict[str, object] = {}

    def entries() -> Iterable[tuple[tuple[float, float], Mapping[str, np.ndarray]]]:
        for name, node, daily, record in iter_tier(locations=locations, raw=args.raw):
            names.append(name)
            nodes.append(node)
            files[name] = record
            if args.out is not None:
                kept.append(daily)
            yield node, daily

    digest = content_digest(entries=entries())
    print(f"locations: {len(names)}\ncontent_sha256: {digest}")
    for name, (lat, lon) in zip(names, nodes, strict=True):
        print(f"  {name}: node {lat}, {lon}")
    status = 0
    if expected is None:
        print(f"{provenance_path}: no record yet, nothing to compare")
    elif digest != expected:
        print(f"content digest MISMATCH: recorded {expected}", file=sys.stderr)
        status = 1
    else:
        print("content digest matches provenance.json")
    if status == 0 and args.out is not None:
        _publish(
            staged_writer=lambda staged: _tier_dataset(names=names, nodes=nodes, daily=kept).to_netcdf(
                staged, engine="h5netcdf"
            ),
            out=args.out,
        )
        print(f"wrote: {args.out}")
    if args.record is not None:
        record = {"dataset": DATASET, "request_dates": REQUEST_DATES, "content_sha256": digest, "files": files}
        _publish(
            staged_writer=lambda staged: staged.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8"),
            out=args.record,
        )
        print(f"wrote: {args.record}")
    return status


def _tier_dataset(
    names: list[str], nodes: list[tuple[float, float]], daily: list[Mapping[str, np.ndarray]]
) -> xr.Dataset:
    days = np.arange(FIRST_DAY, LAST_DAY + 1, dtype="datetime64[D]")
    coords = {
        "location": names,
        "time": days,
        "latitude": ("location", [lat for lat, _ in nodes]),
        "longitude": ("location", [lon for _, lon in nodes]),
    }
    data = {name: (("location", "time"), np.stack([d[name] for d in daily])) for name in DAILY}
    return xr.Dataset(data, coords=coords)


def _subset(name: str) -> list[tuple[str, float, float]]:
    return t1b_locations() if name == "t1b" else t3_locations()


def main(argv: list[str] | None = None) -> int:
    """Run the ``fetch`` or ``prepare`` command of the ERA5 Penman-Monteith CLI.

    Args:
        argv: Arguments after the program name; ``None`` reads ``sys.argv``.

    Returns:
        The exit status: 0 on success, 1 if the content digest differs from ``provenance.json``.

    Raises:
        SystemExit: On a usage error, a location name that is not in the subset, or an input or output that
            cannot be used.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("fetch")
    command.add_argument("--subset", choices=("t1b", "t3"), required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--only", help="request just this location, to test the request")
    command = sub.add_parser("prepare")
    command.add_argument("--subset", choices=("t1b", "t3"), required=True)
    command.add_argument("--raw", type=Path, required=True)
    command.add_argument("--out", type=Path)
    command.add_argument("--record", type=Path)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        return _prepare(args=args)
    locations = _subset(name=args.subset)
    if args.only is not None:
        locations = [location for location in locations if location[0] == args.only]
        if not locations:
            raise SystemExit(f"{args.only}: not a location of the {args.subset} subset")
    return fetch(locations=locations, out=args.out)


if __name__ == "__main__":
    sys.exit(main())
