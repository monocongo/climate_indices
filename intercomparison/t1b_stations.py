"""Select and rebuild the T1b long station records (REFIMPL-10 follow-up, issue 1718).

The tier is monthly precipitation (mm) and minimum, maximum and mean temperature (degrees C) through
December 2024 for De Bilt (KNMI station 260) and one GHCN-Daily station per class. The selection rule
is in ``docs/research/reference-papers/inputs.md``; this script applies it and changes nothing in it.

Inputs, downloaded by hand into a directory outside the repository:

    B=https://www.ncei.noaa.gov/pub/data/ghcn/daily
    curl -fR -O $B/ghcnd-stations.txt -O $B/ghcnd-inventory.txt -O $B/ghcnd-version.txt \\
        -O $B/readme.txt -O $B/ghcnd_all.tar.gz
    curl -fR -O https://cdn.knmi.nl/knmi/map/page/klimatologie/gegevens/daggegevens/etmgeg_260.zip

Usage:
    python intercomparison/t1b_stations.py select  --stations ghcnd-stations.txt \\
        --inventory ghcnd-inventory.txt --ghcnd ghcnd_all.tar.gz
    python intercomparison/t1b_stations.py prepare --ghcnd ghcnd_all.tar.gz --knmi etmgeg_260.zip [--out DIR]

``select`` writes ``inputs/t1b/selection.json`` and refuses to run once that file exists: a later
retrieval does not select again. ``prepare`` rebuilds one CSV per selected station and checks the
tier digest against ``inputs/t1b/provenance.json``; it exits 1 on a mismatch and writes ``--out``
only after a match. The digest is the SHA-256 of the ``shasum -a 256`` listing of the CSV files by
file name in C-locale order. NCEI and KNMI revise their files in place, so a new download may differ.

``--ghcnd`` is the ``ghcnd_all`` tarball or a directory of ``.dly`` files. Only stations whose
inventory years allow eligibility are read: each of PRCP, TMAX and TMIN needs at least 27 years in
1991-2020, and the years common to all three through 2024 must hold at least 480 months. The
inventory counts unflagged values, so both conditions are necessary for eligibility and neither
removes a station that is eligible in the snapshot the inventory describes (for the recorded
retrieval, five days older than the tarball).
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import os
import re
import sys
import tarfile
import zipfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple, cast

import numpy as np

T1B_DIR = Path(__file__).resolve().parent / "inputs" / "t1b"
SELECTION_PATH = T1B_DIR / "selection.json"
PROVENANCE_PATH = T1B_DIR / "provenance.json"

LAST_YEAR = 2024
NORMALS = (1991, 2020)
MIN_NORMAL_YEARS = 27
SPANS = (960, 720, 480)
CLASSES = ("arid, zero-heavy", "monsoonal", "humid", "high latitude")
ELEMENTS = (b"PRCP", b"TMAX", b"TMIN")
MISSING = -9999
DE_BILT_WMO = "06260"
ANCHOR_FILE = "KNMI260.csv"
STATION_ID = re.compile(r"[A-Za-z0-9_-]{11}")
SHA256 = re.compile(r"[a-f0-9]{64}")


class Series(NamedTuple):
    """The valid months of one station; ``month`` is ``year * 12 + month - 1``."""

    month: np.ndarray
    prcp_tenths: np.ndarray
    tmax: np.ndarray
    tmin: np.ndarray
    tmean: np.ndarray


class Stats(NamedTuple):
    """What eligibility and the choice within a class need."""

    span: int
    valid: int
    min_normal_years: int


class Candidate(NamedTuple):
    station: str
    cls: str | None
    stats: Stats


def parse_dly(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Month indices and daily values, shape (months, 3 elements, 31 days), from one ``.dly`` file.

    Values are integer tenths in the order of ``ELEMENTS``; every missing day is ``MISSING``.
    """
    rows = []
    months = []
    for number, line in enumerate(data.splitlines(), start=1):
        if line[17:21] not in ELEMENTS:
            continue
        year, month = _dly_date(line, number)
        if year <= LAST_YEAR:
            rows.append(line)
            months.append(year * 12 + month - 1)
    if not rows:
        return np.empty(0, dtype=np.int64), np.empty((0, 3, 31), dtype=np.int64)
    station = rows[0][:11].decode("ascii", errors="replace")
    if any(len(row) < 268 for row in rows):  # the last source flag may be trimmed
        raise SystemExit(f"{station}: short .dly record")
    table = np.frombuffer(b"".join(row[:269].ljust(269) for row in rows), dtype=np.uint8).reshape(len(rows), 269)
    cells = table[:, 21:].reshape(len(rows), 31, 8)
    try:
        values = np.ascontiguousarray(cells[:, :, :5]).view("S5")[:, :, 0].astype(np.int64)
    except ValueError as error:
        raise SystemExit(f"{station}: invalid .dly daily value: {error}") from error
    element = np.array([ELEMENTS.index(row[17:21]) for row in rows])
    missing = cells[:, :, 6] != ord(" ")  # any quality flag
    missing |= (element == 0)[:, None] & (cells[:, :, 5] == ord("P"))  # missing presumed zero
    trace = (element == 0)[:, None] & (cells[:, :, 5] == ord("T"))
    values = np.where(missing, MISSING, np.where(trace & (values != MISSING), 0, values))
    month_index = np.array(months)
    if len(np.unique(month_index * 3 + element)) != len(rows):
        raise SystemExit(f"{station}: duplicate .dly record")
    index, position = np.unique(month_index, return_inverse=True)
    grid = np.full((len(index), 3, 31), MISSING, dtype=np.int64)
    grid[position, element] = values
    return index, grid


def _dly_date(line: bytes, number: int) -> tuple[int, int]:
    stamp = line[11:17]
    if stamp.isdigit():
        year, month = int(stamp[:4]), int(stamp[4:])
        if year > 0 and 1 <= month <= 12:
            return year, month
    station = line[:11].decode("ascii", errors="replace")
    raise SystemExit(f"{station}: invalid .dly date on line {number}")


def _knmi_row(columns: list[str], line: str, number: int) -> tuple[int, int, list[int | None]] | None:
    """``(month index, day, [RH, TX, TN])`` of one data line; ``None`` after ``LAST_YEAR``."""
    try:
        row = dict(zip(columns, (field.strip() for field in line.split(",")), strict=True))
        stamp = row["YYYYMMDD"]
        if len(stamp) != 8 or not stamp.isdigit():
            raise ValueError(f"invalid YYYYMMDD: {stamp!r}")
        year, month, day = int(stamp[:4]), int(stamp[4:6]), int(stamp[6:])
        date(year, month, day)
        if year > LAST_YEAR:
            return None
        values = [int(row[name]) if row[name] else None for name in ("RH", "TX", "TN")]
    except (KeyError, ValueError) as error:
        raise SystemExit(f"KNMI file: malformed row on line {number}: {error}") from error
    return year * 12 + month - 1, day, values


def _knmi_store(grid: np.ndarray, day: int, values: list[int | None]) -> None:
    """Write one day of ``[RH, TX, TN]`` into a month grid; ``RH`` of -1 is a trace."""
    for element, value in enumerate(values):
        if value is not None:
            grid[element, day - 1] = 0 if element == 0 and value == -1 else value


def parse_knmi(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """The ``parse_dly`` layout from a KNMI ``etmgeg`` text file (``RH``, ``TX``, ``TN``)."""
    columns: list[str] = []
    months: dict[int, np.ndarray] = {}
    for number, line in enumerate(data.decode("ascii", errors="replace").splitlines(), start=1):
        if line.startswith("# STN"):
            columns = [name.strip() for name in line.lstrip("# ").split(",")]
            continue
        if not columns or not line.strip() or (parsed := _knmi_row(columns, line, number)) is None:
            continue
        month, day, values = parsed
        grid = months.setdefault(month, np.full((3, 31), MISSING, dtype=np.int64))
        _knmi_store(grid, day, values)
    if not months:
        raise SystemExit("no daily rows found in the KNMI file")
    index = np.array(sorted(months))
    return index, np.stack([months[i] for i in index])


def monthly(index: np.ndarray, grid: np.ndarray) -> Series:
    """Apply the month rule: no missing precipitation day, at most 3 missing days of each temperature."""
    lengths = np.array([calendar.monthrange(i // 12, i % 12 + 1)[1] for i in index.tolist()], dtype=np.int64)
    present = (grid != MISSING) & (np.arange(31) < lengths[:, None])[:, None, :]
    count = present.sum(axis=2)
    valid = (count[:, 0] == lengths) & (lengths - count[:, 1] <= 3) & (lengths - count[:, 2] <= 3)
    total = np.where(present, grid, 0).sum(axis=2)[valid]
    count = count[valid]
    tmax = total[:, 1] / (10 * count[:, 1])
    tmin = total[:, 2] / (10 * count[:, 2])
    return Series(index[valid], total[:, 0], tmax, tmin, (tmax + tmin) / 2)


def _normal_months(series: Series) -> np.ndarray:
    year = series.month // 12
    selected: np.ndarray = (year >= NORMALS[0]) & (year <= NORMALS[1])
    return selected


def record_stats(series: Series) -> Stats:
    if not series.month.size:
        return Stats(0, 0, 0)
    years = np.bincount(series.month[_normal_months(series)] % 12, minlength=12)
    return Stats(int(series.month[-1] - series.month[0] + 1), int(series.month.size), int(years.min()))


def _meets(stats: Stats, span: int) -> bool:
    return stats.span >= span and 100 * stats.valid >= 95 * stats.span and stats.min_normal_years >= MIN_NORMAL_YEARS


def eligible(series: Series, span: int) -> bool:
    return _meets(record_stats(series), span)


def classify(series: Series, latitude: float) -> str | None:
    """The first class whose condition the 1991-2020 valid months meet; exact at every threshold."""
    normal = _normal_months(series)
    month, tenths = series.month[normal] % 12, series.prcp_tenths[normal]
    if len(np.unique(month)) < 12:
        return None
    means = [Fraction(int(tenths[month == m].sum()), 10 * int((month == m).sum())) for m in range(12)]
    annual = sum(means, Fraction(0))
    warm = sum((means[m] for m in (range(3, 9) if latitude >= 0 else (9, 10, 11, 0, 1, 2))), Fraction(0))
    conditions = (
        annual < 250 and 4 * int((tenths == 0).sum()) >= tenths.size,
        annual >= 500 and 5 * warm >= 4 * annual,
        annual >= 1000 and min(means) >= 50,
        abs(latitude) >= 60,
    )
    return next((name for name, met in zip(CLASSES, conditions, strict=True) if met), None)


def pick(candidates: list[Candidate]) -> list[dict[str, object]]:
    """Per class, the eligible station with the most valid months (lowest ID on a tie), lowering the span if empty."""
    picks: list[dict[str, object]] = []
    for cls in CLASSES:
        for span in SPANS:
            pool = [c for c in candidates if c.cls == cls and _meets(c.stats, span)]
            if pool:
                best = min(pool, key=lambda c: (-c.stats.valid, c.station))
                picks.append(
                    {
                        "class": cls,
                        "id": best.station,
                        "span_used": span,
                        "eligible_stations": len(pool),
                        "span_months": best.stats.span,
                        "valid_months": best.stats.valid,
                    }
                )
                break
        else:
            picks.append({"class": cls, "id": None, "span_used": None, "eligible_stations": 0})
    return picks


def prefilter(inventory: Path) -> set[str]:
    """Stations whose inventory years allow eligibility (a necessary condition; see the module docstring)."""
    years: dict[str, dict[str, tuple[int, int]]] = {}
    with inventory.open(encoding="ascii") as handle:
        for number, line in enumerate(handle, start=1):
            element = line[31:35]
            if element.encode() in ELEMENTS:
                try:
                    years.setdefault(line[:11], {})[element] = (int(line[36:40]), int(line[41:45]))
                except ValueError as error:
                    raise SystemExit(f"{inventory}: malformed inventory on line {number}: {error}") from error
    kept = set()
    for station, found in years.items():
        if len(found) < len(ELEMENTS):
            continue
        normal = min(min(last, NORMALS[1]) - max(first, NORMALS[0]) + 1 for first, last in found.values())
        common = min(LAST_YEAR, *(last for _, last in found.values())) - max(first for first, _ in found.values()) + 1
        if normal >= MIN_NORMAL_YEARS and 12 * common >= SPANS[-1]:
            kept.add(station)
    return kept


def station_list(path: Path) -> dict[str, dict[str, object]]:
    """Metadata by ID from ``ghcnd-stations.txt``."""
    stations: dict[str, dict[str, object]] = {}
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            station = line[:11]
            if not STATION_ID.fullmatch(station):
                raise SystemExit(f"{path}: invalid station ID on line {number}")
            try:
                stations[station] = {
                    "name": line[41:71].strip(),
                    "latitude": float(line[12:20]),
                    "longitude": float(line[21:30]),
                    "elevation_m": float(line[31:37]),
                    "wmo_id": line[80:85].strip(),
                }
            except ValueError as error:
                raise SystemExit(f"{path}: malformed station on line {number}: {error}") from error
    return stations


def _tar_members(source: Path, wanted: set[str]) -> Iterator[tuple[str, bytes]]:
    with tarfile.open(source, "r|gz") as tar:
        for member in tar:
            station = Path(member.name).stem
            if member.isfile() and member.name.endswith(".dly") and station in wanted:
                handle = tar.extractfile(member)
                if handle is None:
                    raise SystemExit(f"{source}: cannot read {member.name}")
                yield station, handle.read()


def _directory_members(source: Path, wanted: set[str]) -> Iterator[tuple[str, bytes]]:
    for station in sorted(wanted):
        path = source / f"{station}.dly"
        if path.is_file():
            yield station, path.read_bytes()


def dly_files(source: Path, wanted: set[str]) -> Iterator[tuple[str, bytes]]:
    """``(station, bytes)`` for every wanted station in a tarball or directory; exits if one is absent."""
    found: set[str] = set()
    members = _directory_members if source.is_dir() else _tar_members
    for station, data in members(source, wanted):
        found.add(station)
        yield station, data
    if absent := sorted(wanted - found):
        raise SystemExit(f"{source}: {len(absent)} wanted stations are absent, first {absent[:3]}")


def to_csv(series: Series) -> str:
    """Every month from the first to the last valid one; an invalid month has empty fields."""
    if not series.month.size:
        raise SystemExit("a station has no valid month")
    rows = ["month,precip_mm,tmin_c,tmax_c,tmean_c"]
    position = {int(i): n for n, i in enumerate(series.month)}
    for i in range(int(series.month[0]), int(series.month[-1]) + 1):
        n = position.get(i)
        values = (
            ["", "", "", ""]
            if n is None
            else [repr(float(v)) for v in (series.prcp_tenths[n] / 10, series.tmin[n], series.tmax[n], series.tmean[n])]
        )
        rows.append(",".join([f"{i // 12:04d}-{i % 12 + 1:02d}", *values]))
    return "\n".join(rows) + "\n"


def listing_digest(files: dict[str, str]) -> str:
    listing = "".join(f"{hashlib.sha256(files[name].encode()).hexdigest()}  {name}\n" for name in sorted(files))
    return hashlib.sha256(listing.encode()).hexdigest()


def _knmi_bytes(path: Path) -> bytes:
    if not zipfile.is_zipfile(path):
        return path.read_bytes()
    with zipfile.ZipFile(path) as archive:
        try:
            return archive.read("etmgeg_260.txt")
        except KeyError as error:
            raise SystemExit(f"{path}: the zip has no etmgeg_260.txt") from error


def build(ghcnd: Path, knmi: Path, selection: object) -> dict[str, str]:
    """CSV text by file name for the anchor and every selected station."""
    classes = selection.get("classes") if isinstance(selection, dict) else None
    if not isinstance(classes, list):
        raise SystemExit(f"{SELECTION_PATH}: classes is not a list")
    wanted = set()
    for entry in classes:
        if not isinstance(entry, dict) or "id" not in entry:
            raise SystemExit(f"{SELECTION_PATH}: class entry has no station ID")
        station = entry["id"]
        if station is not None:
            if not isinstance(station, str) or not STATION_ID.fullmatch(station):
                raise SystemExit(f"{SELECTION_PATH}: invalid station ID {station!r}")
            wanted.add(station)
    files = {ANCHOR_FILE: to_csv(monthly(*parse_knmi(_knmi_bytes(knmi))))}
    for station, data in dly_files(ghcnd, wanted):
        files[f"{station}.csv"] = to_csv(monthly(*parse_dly(data)))
    return files


def _select(args: argparse.Namespace) -> int:
    if SELECTION_PATH.exists():
        raise SystemExit(f"{SELECTION_PATH}: stations are already selected; a later retrieval does not select again")
    stations = station_list(args.stations)
    kept = prefilter(args.inventory)
    if unlisted := sorted(kept - stations.keys()):
        raise SystemExit(f"{args.stations}: inventory stations are not listed, first {unlisted[:3]}")
    wanted = {s for s in kept if stations[s]["wmo_id"] != DE_BILT_WMO}
    candidates = []
    for station, data in dly_files(args.ghcnd, wanted):
        series = monthly(*parse_dly(data))
        latitude = cast(float, stations[station]["latitude"])
        candidates.append(Candidate(station, classify(series, latitude), record_stats(series)))
    picks = pick(candidates)
    for entry in picks:
        if entry["id"] is not None:
            entry.update(stations[str(entry["id"])])
        print(entry)
    selection = {
        "data_through": f"{LAST_YEAR}-12",
        "anchor": {"id": Path(ANCHOR_FILE).stem, "chosen_by": "fixed by rule, not selected"},
        "candidates_read": len(candidates),
        "classes": picks,
    }
    SELECTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    partial = SELECTION_PATH.with_name(f".{SELECTION_PATH.name}.{os.getpid()}.tmp")
    try:
        partial.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
        os.link(partial, SELECTION_PATH)  # atomic, and fails if a selection already exists
    finally:
        partial.unlink(missing_ok=True)
    return 0


def _write_series(out: Path, files: dict[str, str]) -> None:
    try:
        out.mkdir()
    except FileExistsError as error:
        raise SystemExit(f"{out}: refusing to overwrite an existing path") from error
    with ExitStack() as rollback:
        rollback.callback(out.rmdir)
        for name, text in files.items():
            path = out / name
            with path.open("xb") as handle:
                rollback.callback(path.unlink)
                handle.write(text.encode())
        rollback.pop_all()


def _prepare(args: argparse.Namespace) -> int:
    out: Path | None = args.out
    if out is not None:
        if out.exists() or out.is_symlink():
            raise SystemExit(f"{out}: refusing to overwrite an existing path")
        if not (out.parent.is_dir() and os.access(out.parent, os.W_OK)):
            raise SystemExit(f"{out.parent}: not a writable directory")
    try:
        selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"{SELECTION_PATH}: cannot read the selection: {error}") from error
    try:
        provenance = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"{PROVENANCE_PATH}: cannot read the tier checksum: {error}") from error
    expected = provenance.get("checksum_sha256") if isinstance(provenance, dict) else None
    if not isinstance(expected, str) or not SHA256.fullmatch(expected):
        raise SystemExit(f"{PROVENANCE_PATH}: invalid tier checksum")
    files = build(args.ghcnd, args.knmi, selection)
    for name in sorted(files):
        print(f"{hashlib.sha256(files[name].encode()).hexdigest()}  {name}")
    digest = listing_digest(files)
    print(f"tier digest: {digest}")
    if digest != expected:
        print(f"tier digest MISMATCH: recorded {expected}", file=sys.stderr)
        return 1
    print("tier digest matches inputs/t1b/provenance.json")
    if out is not None:
        _write_series(out, files)
        print(f"wrote: {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the ``select`` or ``prepare`` command of the T1b tier CLI.

    Args:
        argv: Arguments after the program name; ``None`` reads ``sys.argv``.

    Returns:
        The exit status of the command: 0 on success, 1 on a digest mismatch.

    Raises:
        SystemExit: On a usage error, or an input or output that cannot be used.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("select")
    for name in ("--stations", "--inventory", "--ghcnd"):
        select.add_argument(name, type=Path, required=True)
    select.set_defaults(func=_select)
    prepare = sub.add_parser("prepare")
    for name in ("--ghcnd", "--knmi"):
        prepare.add_argument(name, type=Path, required=True)
    prepare.add_argument("--out", type=Path)
    prepare.set_defaults(func=_prepare)
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.func
    try:
        return handler(args)
    except (OSError, tarfile.TarError, zipfile.BadZipFile) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    sys.exit(main())
