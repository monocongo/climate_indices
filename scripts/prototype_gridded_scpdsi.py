"""Prototype gridded scPDSI as a per-cell driver over a subset of the T4 grid (REFIMPL-36, issue 1638).

``scpdsi()`` stays per location (ADR-0011); this script only calls it, once per cell, and measures
that. Nothing here is a public API.

    uv run --extra aws python scripts/prototype_gridded_scpdsi.py prepare \\
        --prcp nclimgrid_prcp.nc --tavg nclimgrid_tavg.nc --usgs-awc-dir DIR --out subset.npz
    uv run python scripts/prototype_gridded_scpdsi.py sweep --inputs subset.npz --out results.json

``prepare`` applies the T4 selection rule, takes every ``--stride``-th latitude and longitude,
computes Thornthwaite PET, and harmonizes the USGS/gNATSGO AWC raster onto the full-resolution
grid before striding. ``sweep`` runs each (mode, workers) configuration in a fresh interpreter, so
that one configuration's peak memory is not another's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import multiprocessing
import os
import platform
import subprocess  # nosec B404 # re-runs this interpreter and reads git HEAD
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    Executor,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    wait,
)
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast

import numpy as np
import xarray as xr

from climate_indices import _native_backend
from climate_indices.drought import eto, palmer
from climate_indices.exceptions import ConvergenceError, InsufficientDataError
from climate_indices.provenance import software_identity

ROOT = Path(__file__).resolve().parents[1]

START_YEAR, END_YEAR = 1981, 2024
MM_PER_INCH = 25.4
FULL_GRID_CELLS = 469_758
OUTPUTS = ("pdsi", "phdi", "pmdi", "z")
MODES = ("serial", "thread", "process")
CHUNK_CELLS = 64
AWC_BAND_ROWS = 25
SHARE_CELLS = 200
BIN_DEGREES = 5


def run_chunk(
    precip: np.ndarray,
    pet: np.ndarray,
    awc: np.ndarray,
    first: int,
    *,
    years: tuple[int, int, int] = (START_YEAR, START_YEAR, END_YEAR),
) -> tuple[int, np.ndarray, list[tuple[int, str, str]]]:
    """Call ``scpdsi()`` on each column of a ``(time, cells)`` chunk, recording the failing cells.

    Calibration failures, missing AWC, infinite climate inputs and empty results are recorded.
    Any other exception aborts the run. ``years`` is the first data year and the first and last
    years of the Calibration Period.

    Returns the chunk's first cell index, an ``(output, time, cells)`` array that stays NaN for
    a failed cell, and ``(cell, failure class, message)`` for each failure.
    """
    outputs = np.full((len(OUTPUTS), *precip.shape), np.nan)
    failures: list[tuple[int, str, str]] = []
    infinite = np.logical_or(np.any(np.isinf(precip), axis=0), np.any(np.isinf(pet), axis=0))
    # a pool thread starts from NumPy's default error state, under which every call takes the Python path
    with np.errstate(all="ignore"):
        if palmer._native is not None and not _native_backend.policy_allows():
            raise RuntimeError("the floating-point reporting policy keeps scpdsi() off the Rust kernels")
        for cell in range(precip.shape[1]):
            if not np.isfinite(awc[cell]):
                failures.append((first + cell, "MissingAwc", "no available water capacity for this cell"))
                continue
            if infinite[cell]:
                failures.append((first + cell, "InfiniteClimateInput", "precipitation or PET contains infinity"))
                continue
            try:
                *series, params = palmer.scpdsi(
                    np.ascontiguousarray(precip[:, cell]),
                    np.ascontiguousarray(pet[:, cell]),
                    float(awc[cell]),
                    *years,
                )
            except (ConvergenceError, InsufficientDataError) as error:
                failures.append((first + cell, type(error).__name__, str(error)))
                continue
            if params is None:
                failures.append((first + cell, "AllMissing", "scpdsi() returned no result"))
                continue
            outputs[:, :, cell] = series
    return first, outputs, failures


def _bounded_map(pool: Executor, columns: tuple[Any, ...], window: int) -> Iterator[Any]:
    """:func:`run_chunk` over ``columns`` in completion order, at most ``window`` chunks uncollected.

    ``Executor.map()`` submits everything at once and keeps a finished block until the earlier ones
    are collected; its ``buffersize`` needs Python 3.14.
    """
    pending: set[Future[Any]] = set()
    for arguments in zip(*columns, strict=True):
        pending.add(pool.submit(run_chunk, *arguments))
        if len(pending) >= window:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            while done:
                yield done.pop().result()
    for future in as_completed(pending):
        yield future.result()


def run_grid(
    precip: np.ndarray, pet: np.ndarray, awc: np.ndarray, mode: str, workers: int, chunk: int = CHUNK_CELLS
) -> tuple[np.ndarray, list[tuple[int, str, str]]]:
    """Drive :func:`run_chunk` over every cell, serially or through a thread or process pool."""
    cells = precip.shape[1]
    starts = range(0, cells, chunk)
    columns = (
        [precip[:, s : s + chunk] for s in starts],
        [pet[:, s : s + chunk] for s in starts],
        [awc[s : s + chunk] for s in starts],
        list(starts),
    )
    outputs = np.full((len(OUTPUTS), precip.shape[0], cells), np.nan)
    failures: list[tuple[int, str, str]] = []

    def collect(results: Any) -> None:
        for first, block, failed in results:
            outputs[:, :, first : first + block.shape[2]] = block
            failures.extend(failed)

    if mode == "serial":
        collect(map(run_chunk, *columns))
    else:
        pool: Executor
        if mode == "thread":
            pool = ThreadPoolExecutor(workers)
        else:
            # spawn everywhere: forkserver workers would be missing from the child peak memory
            spawn = multiprocessing.get_context("spawn")
            pool = ProcessPoolExecutor(workers, mp_context=spawn, initializer=_quiet)
        with pool:
            collect(_bounded_map(pool, columns, 2 * workers))
    return outputs, sorted(failures)


def _quiet() -> None:
    """Drop the library's two info events per call, which would otherwise be what is measured."""
    logging.getLogger("climate_indices").setLevel(logging.WARNING)


def failure_bins(lat: np.ndarray, lon: np.ndarray, failed: Sequence[int]) -> list[dict[str, float | int]]:
    """Cells and failures per :data:`BIN_DEGREES` box, for the boxes that hold a failure."""
    boxes = [
        (int(np.floor(a / BIN_DEGREES) * BIN_DEGREES), int(np.floor(o / BIN_DEGREES) * BIN_DEGREES))
        for a, o in zip(lat, lon, strict=True)
    ]
    total, bad = Counter(boxes), Counter(boxes[i] for i in failed)
    return [{"lat": box[0], "lon": box[1], "cells": total[box], "failures": n} for box, n in sorted(bad.items())]


def kernel_share(precip: np.ndarray, pet: np.ndarray, awc: np.ndarray) -> float:
    """Fraction of a serial run's wall clock spent inside the extension's calls."""
    sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
    from rust_vs_python import KernelTimer  # type: ignore[import-not-found]

    native = palmer._native
    timer = KernelTimer(native)
    palmer._native = timer
    try:
        start = time.perf_counter()
        run_chunk(precip, pet, awc, 0)
        elapsed = time.perf_counter() - start
    finally:
        palmer._native = native
    if not timer.calls:
        raise RuntimeError("no Rust kernel was called")
    return float(timer.seconds / elapsed)


def _digest(outputs: np.ndarray) -> str:
    """SHA-256 of the outputs with one NaN bit pattern, hashed a time step at a time."""
    digest = hashlib.sha256()
    for series in outputs:
        for step in series:
            digest.update(np.where(np.isnan(step), np.nan, step).tobytes())
    return digest.hexdigest()


def prepared_array_digest(values: np.ndarray) -> str:
    """Hash dtype, shape and array bytes in C order without copying the full array."""
    digest = hashlib.sha256(f"{values.dtype.str}:{values.shape}:".encode())
    for block in np.nditer(values, flags=["buffered", "external_loop", "zerosize_ok"], order="C"):
        digest.update(cast("np.ndarray", block).tobytes())
    return digest.hexdigest()


def _rss_bytes(*, children: bool = False) -> int:
    import resource

    peak = resource.getrusage(resource.RUSAGE_CHILDREN if children else resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def run(inputs: Path, mode: str, workers: int, repeat: int) -> dict[str, Any]:
    """Measure one configuration over the prepared subset."""
    if palmer._native is None:
        raise SystemExit("the Rust extension is not built; run `uv run maturin develop --release`")
    if repeat < 1:
        raise SystemExit("repeat must be a positive integer")
    with np.load(inputs) as data:
        precip, pet, awc, lat, lon = (data[name] for name in ("precip", "pet", "awc", "lat", "lon"))
    cells = precip.shape[1]
    if cells == 0:
        raise SystemExit(f"{inputs}: no land cells")
    run_grid(precip[:, :2], pet[:, :2], awc[:2], "serial", 1)  # warm-up: imports and first-call setup
    seconds = []
    while True:
        start = time.perf_counter()
        outputs, failures = run_grid(precip, pet, awc, mode, workers)
        seconds.append(time.perf_counter() - start)
        if len(seconds) == repeat:
            break
        del outputs  # one result at a time: a full-grid result is gigabytes
    best = min(seconds)
    result: dict[str, Any] = {
        "mode": mode,
        "workers": workers,
        "cells": cells,
        "months": precip.shape[0],
        "seconds": seconds,
        "ms_per_cell": 1000 * best / cells,
        "cells_per_second": cells / best,
        "full_grid_seconds_extrapolated": best / cells * FULL_GRID_CELLS,
        "peak_rss_bytes": _rss_bytes(),
        "peak_child_rss_bytes": _rss_bytes(children=True),
        "output_sha256": _digest(outputs),
        "failure_count": len(failures),
    }
    if mode == "serial":
        # Sample successful cells across the grid so the timer observes kernel calls.
        valid = np.ones(cells, dtype=bool)
        valid[[cell for cell, _, _ in failures]] = False
        eligible = np.flatnonzero(valid)
        if eligible.size:
            sample = eligible[np.linspace(0, eligible.size - 1, min(SHARE_CELLS, eligible.size), dtype=int)]
            result["extension_share"] = kernel_share(precip[:, sample], pet[:, sample], awc[sample])
    result["failures"] = [
        {
            "cell": cell,
            "lat": float(lat[cell]),
            "lon": float(lon[cell]),
            "awc_inches": float(awc[cell]) if np.isfinite(awc[cell]) else None,
            "class": kind,
            "message": message,
        }
        for cell, kind, message in failures
    ]
    result["failure_classes"] = dict(Counter(kind for _, kind, _ in failures))
    result["failure_bins"] = failure_bins(lat, lon, [cell for cell, _, _ in failures])
    return result


def sweep(inputs: Path, workers: Sequence[int], repeat: int, out: Path) -> None:
    """Run every configuration in its own interpreter and write one JSON record."""
    # GIT_DIR, GIT_WORK_TREE and friends would point git at another repository
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    commit = subprocess.run(  # nosec B603 B607 # fixed arguments
        ["git", "rev-parse", "HEAD"], cwd=ROOT, env=env, capture_output=True, text=True, check=True
    ).stdout.strip()
    tracked_changes = subprocess.run(  # nosec B603 B607 # fixed arguments
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    configurations = [("serial", 1)] + [(mode, n) for mode in MODES[1:] for n in workers]
    runs = []
    with tempfile.TemporaryDirectory() as scratch:
        for mode, n in configurations:
            part = Path(scratch) / f"{mode}-{n}.json"
            command = [sys.executable, str(Path(__file__).resolve()), "run", "--inputs", str(inputs)]
            command += ["--mode", mode, "--workers", str(n), "--repeat", str(repeat), "--out", str(part)]
            # S8705: this interpreter and script, list argv with no shell, argparse-typed values.
            subprocess.run(command, check=True)  # nosec B603 # NOSONAR (S8705)
            # S8707: a fixed name inside this function's own temporary directory.
            runs.append(json.loads(part.read_text(encoding="utf-8")))  # NOSONAR (S8707)
            print(f"{mode} x{n}: {runs[-1]['ms_per_cell']:.3f} ms/cell, {runs[-1]['failure_count']} failures")
    if len({entry["output_sha256"] for entry in runs}) != 1:
        raise SystemExit("the configurations did not produce identical outputs")
    with np.load(inputs) as data:
        provenance = json.loads(str(data["provenance"]))
    record = {
        "commit": commit,
        "worktree_dirty": bool(tracked_changes),
        "machine": {
            "platform": platform.platform(),
            "cpus": os.cpu_count(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
        "inputs": provenance,
        "runs": runs,
    }
    # S8707: the operator's own --out path.
    out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")  # NOSONAR (S8707)


def awc_raster(raster_dir: Path) -> Path:
    """The raster ``load_aws()`` reads: ``USGS_AWC_RASTER`` if set, else the one in ``raster_dir``."""
    from climate_indices import aws_ingest

    raster = aws_ingest._source_raster_path("usgs", raster_dir, env_var="USGS_AWC_RASTER")
    if raster is None:
        raise SystemExit(f"no USGS AWC raster: set USGS_AWC_RASTER or put usgs_awc.tif in {raster_dir}")
    return raster


def harmonized_awc(prcp0: xr.DataArray, raster_dir: Path, cache_dir: Path) -> tuple[np.ndarray, int]:
    """USGS AWC in inches on the whole grid, a latitude band at a time.

    The cells are the grid's own, not the strided ones. A band keeps the 90 m window in memory;
    its one side effect is that a land hole is filled from within its band.
    """
    from climate_indices import aws_ingest

    rows = prcp0.sizes["lat"]
    awc = np.full((rows, prcp0.sizes["lon"]), np.nan)
    filled = 0
    for band in np.array_split(np.arange(rows), -(-rows // AWC_BAND_ROWS)):
        climate = prcp0.isel(lat=band)
        if not bool(climate.notnull().any()):
            continue
        result = aws_ingest.load_aws("usgs", climate, depth_mm="native", raw_dir=raster_dir, cache_dir=cache_dir)
        awc[band] = aws_ingest.aws_mm_to_inches(result.aws.values)
        filled += int(result.filled.values.sum())
        print(f"AWC rows {band[0]}-{band[-1]} done", flush=True)
    return awc, filled


def prepare(prcp_path: Path, tavg_path: Path, raster_dir: Path, cache_dir: Path, stride: int, out: Path) -> None:
    """Write the strided T4 subset, with its PET and AWC, as one ``.npz``."""
    began = time.perf_counter()
    raster = awc_raster(raster_dir)
    sys.path.insert(0, str(ROOT / "intercomparison"))
    import t4_nclimgrid as tier  # type: ignore[import-not-found]

    with ExitStack() as stack:
        prcp, tavg = tier._window(stack, prcp_path, "prcp"), tier._window(stack, tavg_path, "tavg")
        for coordinate in tier.DIMS:
            if not np.array_equal(prcp[coordinate].values, tavg[coordinate].values):
                raise SystemExit(f"prcp and tavg differ in {coordinate} over the window")
        months = np.arange(f"{START_YEAR}-01", f"{END_YEAR + 1}-01", dtype="datetime64[M]")
        if not np.array_equal(prcp["time"].values.astype("datetime64[M]"), months):
            raise SystemExit(f"expected consecutive months from January {START_YEAR} to December {END_YEAR}")
        mask = tier.land_mask(prcp)
        rows, cols = np.nonzero(mask[::stride, ::stride])
        if rows.size == 0:
            raise SystemExit(f"stride {stride} selected no land cells")
        precip_mm = prcp.isel(lat=slice(None, None, stride), lon=slice(None, None, stride)).values[:, rows, cols]
        tavg_c = tavg.isel(lat=slice(None, None, stride), lon=slice(None, None, stride)).values[:, rows, cols]
        lat = prcp["lat"].values[::stride][rows]
        lon = prcp["lon"].values[::stride][cols]
        prcp0 = prcp.isel(time=0).where(mask).load()
    start = time.perf_counter()
    awc_grid, filled = harmonized_awc(prcp0, raster_dir, cache_dir)
    awc_seconds = time.perf_counter() - start
    awc = awc_grid[::stride, ::stride][rows, cols]
    with np.errstate(all="ignore"):
        start = time.perf_counter()
        pet_mm = eto.eto_thornthwaite(
            np.ascontiguousarray(tavg_c[:, :, np.newaxis], dtype=np.float64),
            lat[:, np.newaxis].astype(np.float64),
            START_YEAR,
            spatial_time_major=True,
        )[:, :, 0]
        pet_seconds = time.perf_counter() - start
    precip = precip_mm.astype(np.float64) / MM_PER_INCH
    pet = np.asarray(pet_mm, dtype=np.float64) / MM_PER_INCH
    finite_awc = awc[np.isfinite(awc)]
    arrays = {"precip": precip, "pet": pet, "awc": awc, "lat": lat, "lon": lon}
    provenance = {
        "software": software_identity(),
        "arrays_sha256": {name: prepared_array_digest(values) for name, values in arrays.items()},
        "stride": stride,
        "cells": int(rows.size),
        "prcp": tier.raw_identity(prcp_path),
        "tavg": tier.raw_identity(tavg_path),
        "usgs_awc": tier.raw_identity(raster),
        "awc_filled_cells_full_grid": filled,
        "awc_missing_cells": int(awc.size - finite_awc.size),
        "awc_inches_quantiles": np.quantile(finite_awc, [0, 0.25, 0.5, 0.75, 1]).tolist()
        if finite_awc.size
        else [None] * 5,
        "cells_with_nonfinite_precip": int((~np.isfinite(precip)).any(axis=0).sum()),
        "cells_with_nonfinite_pet": int((~np.isfinite(pet)).any(axis=0).sum()),
        "pet_seconds": pet_seconds,
        "awc_seconds": awc_seconds,
    }
    # taken before the .npz is written, which a real driver would not do
    provenance["prepare_seconds"] = time.perf_counter() - began
    provenance["prepare_peak_rss_bytes"] = _rss_bytes()
    np.savez(out, **arrays, provenance=json.dumps(provenance, allow_nan=False))
    print(json.dumps(provenance, indent=2, allow_nan=False))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    for name in ("--prcp", "--tavg", "--usgs-awc-dir", "--out"):
        p.add_argument(name, type=Path, required=True)
    p.add_argument("--awc-cache-dir", type=Path, default=Path.home() / ".cache" / "climate_indices" / "usgs-awc")
    p.add_argument("--stride", type=int, default=10)
    r = commands.add_parser("run")
    r.add_argument("--mode", choices=MODES, required=True)
    r.add_argument("--workers", type=int, default=1)
    s = commands.add_parser("sweep")
    s.add_argument("--workers", type=int, nargs="+", default=[2, 4, 10])
    for sub in (r, s):
        sub.add_argument("--inputs", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args(argv)
    if sys.platform not in ("darwin", "linux"):
        parser.error("this prototype measures peak RSS on macOS and Linux only")
    _quiet()
    if args.command == "prepare":
        prepare(args.prcp, args.tavg, args.usgs_awc_dir, args.awc_cache_dir, args.stride, args.out)
    elif args.command == "run":
        record = run(args.inputs, args.mode, args.workers, args.repeat)
        # S8707: the --out path of the operator, or the one sweep() chose in its temporary directory.
        args.out.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")  # NOSONAR (S8707)
    else:
        sweep(args.inputs, args.workers, args.repeat, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
