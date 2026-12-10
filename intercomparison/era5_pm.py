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

The tier content digest is the SHA-256 of the nodes' latitude and longitude pairs (little-endian float64,
in location order), then, for each location in order, ``tmax``, ``tmin``, ``d2m``, ``sp``, ``ws10`` and
``ssrd`` as little-endian float32 in day order. Every mean adds the 24 values in time order in float64, so
the digest does not depend on the platform's summation order.

Usage, with CDS credentials in ``~/.cdsapirc`` and the ERA5 licence accepted on the dataset page:

    uv run --with cdsapi==0.7.7 python intercomparison/era5_pm.py fetch --subset t1b --out DIR [--only NAME]

``fetch`` makes one request per location, for the whole period, and keeps each answer unread as
``DIR/<name>.download``; a file that exists is not requested again. The request shape (the ``location``
keys) and the layout of the answer are read from the first retrieved file, not from the dataset form.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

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
REQUEST_DATES = "1940-01-01/2025-01-02"  # the hourly request of the rule: through 2025-01-02 23:00 UTC
DE_BILT = ("KNMI260", 52.10, 5.18)  # KNMI station 260; the rule records that these come from memory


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
    hours = np.asarray(hours, dtype="datetime64[h]")
    series = {"t2m": t2m, "d2m": d2m, "sp": sp, "u10": u10, "v10": v10, "ssrd": ssrd}
    if not np.all(np.diff(hours) == np.timedelta64(1, "h")):
        raise SystemExit("the hourly stamps are not consecutive: an hour is missing or repeated")
    for name, values in series.items():
        if len(values) != len(hours):
            raise SystemExit(f"{name}: {len(values)} values for {len(hours)} stamps")
    days = int((LAST_DAY - FIRST_DAY).astype(np.int64)) + 1
    start = int(
        ((FIRST_DAY.astype("datetime64[h]") - np.timedelta64(utc_offset_hours(lon), "h")) - hours[0]).astype(np.int64)
    )
    if start < 0 or start + 1 + 24 * days > len(hours):
        raise SystemExit("the hourly series does not cover every local day from 1940-01-03 to 2024-12-31")

    def block(values: np.ndarray, shift: int = 0) -> np.ndarray:
        used = np.asarray(values, dtype=np.float64)[start + shift : start + shift + 24 * days]
        if not np.all(np.isfinite(used)):
            raise SystemExit(
                "a value in the hours of the local days is not finite"
            )  # the hours outside them are not read
        return used.reshape(days, 24)

    t, u, v = block(t2m), block(u10), block(v10)
    out = {
        "tmax": t.max(axis=1),
        "tmin": t.min(axis=1),
        "d2m": _sum24(block(d2m)) / 24,
        "sp": _sum24(block(sp)) / 24,
        "ws10": _sum24(np.sqrt(u * u + v * v)) / 24,
        "ssrd": _sum24(block(ssrd, shift=1)),
    }
    return {name: values.astype(np.float32) for name, values in out.items()}


def content_digest(nodes: Sequence[tuple[float, float]], series: Iterable[Mapping[str, np.ndarray]]) -> str:
    """SHA-256 of the nodes and the daily series, as defined in the module docstring.

    Args:
        nodes: The (latitude, longitude) of each location's ERA5 node.
        series: The ``daily_from_hourly`` result of each location, in the order of ``nodes``.

    Returns:
        The hexadecimal digest.

    Raises:
        ValueError: If the number of series differs from the number of nodes.
    """
    digest = hashlib.sha256()
    digest.update(np.asarray(nodes, dtype="<f8").tobytes())
    count = 0
    for daily in series:
        count += 1
        for name in DAILY:
            digest.update(np.ascontiguousarray(daily[name], dtype="<f4").tobytes())
    if count != len(nodes):
        raise ValueError(f"{count} series for {len(nodes)} nodes")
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
    """Request every location that has no file in ``out`` yet, keeping each answer as ``<stem>.download``."""
    import cdsapi  # not a dependency of the package: run with ``uv run --with cdsapi==0.7.7``

    client = cdsapi.Client()
    out.mkdir(parents=True, exist_ok=True)
    for name, lat, lon in locations:
        target = out / f"{stem(name)}.download"
        if target.exists():
            continue
        partial = target.with_suffix(".part")
        client.retrieve(DATASET, request(lat, lon), str(partial))
        os.replace(partial, target)  # a file under its final name is complete
        print(f"{name}: {target.stat().st_size} bytes", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the ``fetch`` command of the ERA5 Penman-Monteith CLI.

    Args:
        argv: Arguments after the program name; ``None`` reads ``sys.argv``.

    Returns:
        The exit status, 0 on success.

    Raises:
        SystemExit: On a usage error or a location name that is not in the subset.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("fetch")
    command.add_argument("--subset", choices=("t1b", "t3"), required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--only", help="request just this location, to test the request")
    args = parser.parse_args(argv)
    locations = t1b_locations() if args.subset == "t1b" else t3_locations()
    if args.only is not None:
        locations = [location for location in locations if location[0] == args.only]
        if not locations:
            raise SystemExit(f"{args.only}: not a location of the {args.subset} subset")
    return fetch(locations, args.out)


if __name__ == "__main__":
    sys.exit(main())
