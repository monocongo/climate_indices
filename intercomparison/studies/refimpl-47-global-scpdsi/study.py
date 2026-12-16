"""REFIMPL-47 (issue 1740): characterize ``scpdsi()`` against the CRU global scPDSI product.

The design is pre-registered in ``docs/research/reference-papers/global-scpdsi.md``. The study runs
``scpdsi()`` on the cells of ``T3/global-sample`` (``intercomparison/inputs/t3/selection.json``) with
CRU TS 4.10 precipitation and PET and compares the result with CRU scPDSI 1903-2025. It is a
characterization: no tolerance applies to the agreement.

usage:
    study.py prepare --work DIR --pre PRE.nc --pet PET.nc --product SCPDSI.nc --awc wrroot.asc
    study.py run     --work DIR --name {run-1,run-2}
    study.py compare --work DIR [--prereg-tag prereg/1740-1]

``prepare`` checks each file against the digest pinned below and writes ``prepared.npz`` and
``prepared.json``. ``run`` calls ``scpdsi()`` once per cell, through the driver of
``scripts/prototype_gridded_scpdsi.py`` on the Rust kernels, and writes ``<name>/outputs.npz`` and
``<name>/manifest.json``. ``compare`` writes ``results/metrics.json`` and ``results/manifest.json``
from ``run-1``. A ``run-2`` must repeat ``run-1``'s prepared input, harness and environment, both from
a clean tree, and then the manifest decides H1. With ``--prereg-tag`` (passed to ``compare``)
``prepare`` and both runs must also come from the commit being compared, with a clean tree.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import re
import sys
import time
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "intercomparison"), str(ROOT / "docs/research/reference-papers/containers")]
import _provenance  # noqa: E402
import contract  # noqa: E402
import metrics  # noqa: E402
import t3_global_sample as t3  # noqa: E402

from scripts import gridded_palmer_conus as conus  # noqa: E402
from scripts import prototype_gridded_scpdsi as prototype  # noqa: E402

FIRST_YEAR, LAST_YEAR = 1901, 2025
# data start and Calibration Period; the product's calperiod attribute is 1901-2025
YEARS = (FIRST_YEAR, FIRST_YEAR, LAST_YEAR)
MONTHS = np.arange(f"{FIRST_YEAR}-01", f"{LAST_YEAR + 1}-01", dtype="datetime64[M]")
PRODUCT_START = 24  # the product starts in January 1903, the 25th month
# window -> months of the product's 1903-2025 axis; 2025 is the year CRU expects to revise most
WINDOWS = {"1903-2025": slice(None), "2025": slice(-12, None)}
SEED = 1740
# Palmer's category boundaries, as in REFIMPL-31; the five classes below -0.5 are drought
PDSI_EDGES = (-4.0, -3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0, 4.0)
IMPLEMENTATIONS = ("climate_indices", "cru_scpdsi")
COMMON = {"rung": "P0", "independence": "unknown"}  # the product's code is not public
SELECTION_PATH = ROOT / "intercomparison/inputs/t3/selection.json"
# SHA-256 of each file prepare reads; the CRU TS digests are of the decompressed files
PINNED = {
    "pre": "efe27c453101fd8b98b0544a198f457b872cf983a9cadb791ecd8e9cddbb3eae",
    "pet": "0bc9a1319f76d93a9f8fb8517ce82399b8c5f6e59dfcf26d802f0dbbd1e00715",
    "product": "36a05706112b3d99910bf14ce298de55454a753554ab9ad1ba792944ec5bcd21",
    "awc": "9d296e904990f587966d6220e9c3382248e4b948fd3ded1a2c580f1ef15df2c1",
}
# Webb et al. (2000) wrroot.asc: potential storage of water in the root zone, mm, 1 degree
AWC_HEADER = {"ncols": 360, "nrows": 180, "xllcorner": -180, "yllcorner": -90, "cellsize": 1, "nodata_value": -9999}
PREPARED = ("lat", "lon", "precip", "pet", "awc", "product")
RUN_NAMES = ("run-1", "run-2")
PREPARED_NPZ, PREPARED_JSON, MANIFEST_JSON = "prepared.npz", "prepared.json", "manifest.json"


def selected_cells() -> tuple[list[str], list[str]]:
    """The T3 cells as ``lat:lon`` names and their strata, in the order of selection.json."""
    cells = contract.read_json(SELECTION_PATH)["cells"]
    return [c for members in cells.values() for c in members], [s for s, members in cells.items() for _ in members]


def _positions(coordinate: np.ndarray, wanted: Sequence[str], what: str) -> np.ndarray:
    at = {f"{value:.2f}": i for i, value in enumerate(coordinate)}
    if missing := sorted(set(wanted) - set(at)):
        raise SystemExit(f"{what}: no cell centred on {missing[:5]}")
    return np.array([at[w] for w in wanted])


def _months(time_values: np.ndarray, expected: np.ndarray, path: Path) -> None:
    if not np.issubdtype(time_values.dtype, np.datetime64) or not np.array_equal(
        time_values.astype("datetime64[M]"), expected
    ):
        raise SystemExit(f"{path}: the time axis is not every month {expected[0]} through {expected[-1]}")


def read_cru_ts(path: Path, name: str, lats: Sequence[str], lons: Sequence[str]) -> np.ndarray:
    """One CRU TS 4.10 variable at the named cells, as a float64 (month, cell) array in its own units."""
    with xr.open_dataset(path) as dataset:
        if name not in dataset or set(dataset[name].dims) != set(t3.DIMS):
            raise SystemExit(f"{path}: expected a variable {name} with dimensions {t3.DIMS}")
        if (units := dataset[name].attrs.get("units")) != t3.UNITS[name]:
            raise SystemExit(f"{path}: {name} has units {units!r}, expected {t3.UNITS[name]!r}")
        _months(dataset["time"].values, MONTHS, path)
        rows = _positions(dataset["lat"].values, lats, f"{path} lat")
        columns = _positions(dataset["lon"].values, lons, f"{path} lon")
        variable = dataset[name].transpose(*t3.DIMS)
        values = np.empty((MONTHS.size, len(rows)))
        for row in np.unique(rows):  # one latitude at a time keeps the 6 GB grid out of memory
            here = rows == row
            values[:, here] = variable.isel(lat=int(row)).values[:, columns[here]]
    return values


def monthly_total(per_day: np.ndarray) -> np.ndarray:
    """A (month, cell) array of daily rates over MONTHS as month totals."""
    days = ((MONTHS + 1).astype("datetime64[D]") - MONTHS.astype("datetime64[D]")).astype(np.int64)
    return per_day * days[:, np.newaxis]


def read_product(path: Path, lats: Sequence[str], lons: Sequence[str]) -> np.ndarray:
    """CRU scPDSI at the named cells as a (month, cell) array over 1903-2025; missing values are NaN."""
    with xr.open_dataset(path, engine="h5netcdf") as dataset:
        _months(dataset["time"].values, MONTHS[PRODUCT_START:], path)
        rows = _positions(dataset["latitude"].values, lats, f"{path} latitude")
        columns = _positions(dataset["longitude"].values, lons, f"{path} longitude")
        variable = dataset["scpdsi"].transpose("time", "latitude", "longitude")
        series = [variable.isel(latitude=int(r), longitude=int(c)).values for r, c in zip(rows, columns, strict=True)]
    return np.stack(series, axis=1).astype(np.float64)


def read_awc(path: Path, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Webb et al. root-zone water storage at the 1 degree cell holding each centre, in inches.

    A NODATA or non-positive value is NaN.
    """
    with path.open(encoding="ascii") as handle:
        header = {}
        for _ in AWC_HEADER:
            key, value = handle.readline().split()
            header[key.lower()] = float(value)
        grid = np.loadtxt(handle)
    if header != AWC_HEADER or grid.shape != (AWC_HEADER["nrows"], AWC_HEADER["ncols"]):
        raise SystemExit(f"{path}: expected the 1 degree global grid {AWC_HEADER}, got {header} {grid.shape}")
    mm = grid[np.floor(90.0 - lat).astype(int), np.floor(lon + 180.0).astype(int)]
    return np.where(mm > 0, mm / prototype.MM_PER_INCH, np.nan)


def prepared_digest(arrays: dict[str, np.ndarray]) -> str:
    """SHA-256 of each cell name and stratum, then each array of PREPARED as little-endian float64."""
    labels = (f"{cell} {stratum}" for cell, stratum in zip(arrays["cell"], arrays["stratum"], strict=True))
    digest = hashlib.sha256("\n".join(labels).encode("ascii"))
    for name in PREPARED:
        digest.update(np.ascontiguousarray(arrays[name], dtype="<f8").tobytes())
    return digest.hexdigest()


def _check_pinned(paths: dict[str, Path]) -> dict[str, str]:
    # streamed: the decompressed pre file is 6.2 GB, and contract.sha256_file reads a file whole
    digests = {name: _provenance.artifact_sha256(path) for name, path in paths.items()}
    if wrong := [f"{paths[n]}: {d}, pinned {PINNED[n]}" for n, d in digests.items() if d != PINNED[n]]:
        raise SystemExit("not the pinned files:\n  " + "\n  ".join(wrong))
    return digests


def prepare(work: Path, paths: dict[str, Path]) -> None:
    started_at = _provenance.snapshot(ROOT)
    if (work / PREPARED_NPZ).exists():
        raise SystemExit(f"{work / PREPARED_NPZ}: refusing to overwrite")
    digests = _check_pinned(paths)
    cells, strata = selected_cells()
    lats, lons = zip(*(cell.split(":") for cell in cells), strict=True)
    lat, lon = np.array(lats, dtype=float), np.array(lons, dtype=float)
    arrays = {
        "cell": np.array(cells),
        "stratum": np.array(strata),
        "lat": lat,
        "lon": lon,
        "precip": read_cru_ts(paths["pre"], "pre", lats, lons) / prototype.MM_PER_INCH,
        "pet": monthly_total(read_cru_ts(paths["pet"], "pet", lats, lons)) / prototype.MM_PER_INCH,
        "awc": read_awc(paths["awc"], lat, lon),
        "product": read_product(paths["product"], lats, lons),
    }
    if _provenance.snapshot(ROOT) != started_at:
        raise SystemExit("the checkout changed during prepare; nothing written")
    work.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(work / PREPARED_NPZ, **arrays)
    record = {
        "inputs": digests,
        "prepared_sha256": prepared_digest(arrays),
        "cells": len(cells),
        "units": "inches",
        "harness": _provenance.environment(ROOT),
    }
    contract.write_json(work / PREPARED_JSON, record)
    print(f"{len(cells)} cells, prepared_sha256 {record['prepared_sha256']}")


def load_prepared(work: Path) -> tuple[dict[str, np.ndarray], str]:
    """The prepared arrays, checked against the digest prepare recorded."""
    with np.load(work / PREPARED_NPZ) as stored:
        arrays = {name: stored[name] for name in stored.files}
    digest = prepared_digest(arrays)
    if digest != (recorded := contract.read_json(work / PREPARED_JSON)["prepared_sha256"]):
        raise SystemExit(f"{work / PREPARED_NPZ}: digest {digest}, prepare recorded {recorded}")
    return arrays, digest


def compute(arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, list[tuple[int, str, str]]]:
    """``scpdsi()`` outputs (output, month, cell) and the failing cells; non-finite climate input is a failure."""
    precip, pet, awc = arrays["precip"], arrays["pet"], arrays["awc"]
    finite = np.isfinite(precip).all(axis=0) & np.isfinite(pet).all(axis=0)
    _, part, failed = prototype.run_chunk(precip[:, finite], pet[:, finite], awc[finite], 0, years=YEARS)
    outputs = np.full((len(prototype.OUTPUTS), *precip.shape), np.nan)
    outputs[:, :, finite] = part
    index = np.flatnonzero(finite)
    failures = [(int(index[cell]), kind, message) for cell, kind, message in failed]
    failures += [
        (int(i), "NonFiniteClimateInput", "precipitation or PET is not finite") for i in np.flatnonzero(~finite)
    ]
    # the driver tests AWC only for the columns it receives, so a cell held back here needs its own reason
    failures += [
        (int(i), "MissingAwc", "no available water capacity for this cell")
        for i in np.flatnonzero(~finite & ~np.isfinite(awc))
    ]
    return outputs, sorted(failures)


def run(work: Path, name: str) -> None:
    started_at = _provenance.snapshot(ROOT)
    conus._require_native()
    out = work / name
    if out.exists():
        raise SystemExit(f"{out}: refusing to overwrite")
    arrays, digest = load_prepared(work)
    start = time.perf_counter()
    outputs, failures = compute(arrays)
    seconds = time.perf_counter() - start
    if _provenance.snapshot(ROOT) != started_at:
        raise SystemExit("the checkout changed during the run; nothing written")
    out.mkdir(parents=True)
    np.savez_compressed(out / "outputs.npz", **dict(zip(prototype.OUTPUTS, outputs, strict=True)))
    manifest = {
        "prepared_sha256": digest,
        "output_sha256": prototype._digest(outputs),
        "years": list(YEARS),
        "failures": [{"cell": str(arrays["cell"][i]), "index": i, "class": k, "message": m} for i, k, m in failures],
        "seconds": round(seconds, 1),
        "harness": _provenance.environment(ROOT),
        **conus._identity(),
    }
    contract.write_json(out / MANIFEST_JSON, manifest)
    print(f"{name}: {len(failures)} failing cells, output_sha256 {manifest['output_sha256']}, {seconds:.0f} s")


def exclusions(arrays: dict[str, np.ndarray], failures: Sequence[dict[str, Any]]) -> dict[int, list[str]]:
    """The reasons each excluded cell is not compared, keyed by cell index."""
    reasons: dict[int, list[str]] = collections.defaultdict(list)
    for failure in failures:
        reasons[int(failure["index"])].append(failure["class"])
    for i in np.flatnonzero(~np.isfinite(arrays["product"]).any(axis=0)):
        reasons[int(i)].append("ProductMasked")
    return dict(sorted(reasons.items()))


def cell_records(
    x: np.ndarray, y: np.ndarray, *, cell: str, window: str
) -> tuple[list[dict[str, Any]], list[tuple[int, str, float]]]:
    """One cell and window: its records (rows 4 to 9), and the (row, key, value) scalars to summarize."""
    common = {"implementations": list(IMPLEMENTATIONS), "unit": cell, **COMMON}
    options: dict[str, Any] = {"window": window}
    on_edges = {**options, "edges": list(PDSI_EDGES)}
    measured: list[tuple[int, dict[str, Any], dict[str, Any]]] = [
        (4, metrics.pair_agreement(x, y), options),
        (5, metrics.difference_class(x, y, edges=PDSI_EDGES), on_edges),
        (6, metrics.class_change_share(x, y, scale=PDSI_EDGES, drought_codes=metrics.DROUGHT_CODES), on_edges),
        (7, metrics.category_agreement(x, y, scale=PDSI_EDGES), on_edges),
    ]
    mismatch = metrics.mask_mismatch(x, y)
    records = [metrics.record(row, values, options=opts, **common) for row, values, opts in measured]
    records += [
        metrics.record(8, metrics.confusion_matrix(x, y, scale=PDSI_EDGES), options=on_edges, **common),
        metrics.record(9, mismatch, options=options, **common),
    ]
    scalars = [
        (row, key, value) for row, values, _ in measured for key, value in values.items() if key not in ("n", "class")
    ]
    return records, [*scalars, (9, "mask_mismatch", mismatch)]


def summary_records(scalars: dict[tuple[str, str, int, str], np.ndarray]) -> list[dict[str, Any]]:
    """Rows 16 and 17 for each (window, group, row, scalar) over its units; an excluded unit is NaN."""
    records = []
    common = {"implementations": list(IMPLEMENTATIONS), "unit": None, **COMMON}
    for (window, group, row, key), values in scalars.items():
        options = {"window": window, "group": group, "scalar": key, "of_row": row}
        records.append(metrics.record(16, metrics.across_unit_summary(values), options=options, **common))
        interval = metrics.median_interval(values, seed=SEED, row=row)  # keyed on the summarized row
        records.append(metrics.record(17, interval, options={**options, "seed": SEED}, **common))
    return records


def c3_counts(
    classes: dict[tuple[str, str], collections.Counter[str]],
    matrices: dict[tuple[str, str], Any],
    groups: Collection[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Per window and group, the compared cells in each row 5 class and their summed row 8 matrices, as counts and
    shares (protocol C3). Class shares are over the compared cells, matrix shares over their finite month pairs; with
    no pair the matrix share is undefined (null)."""
    # every group of the sample, as row 16 has: a stratum with no compared cell counts zero
    zero = metrics.confusion_matrix(np.array([]), np.array([]), scale=PDSI_EDGES)
    counts: dict[str, dict[str, dict[str, Any]]] = {}
    for window in WINDOWS:
        counts[window] = {}
        for group in groups:
            compared = sum(classes[window, group].values())
            matrix = matrices[window, group] + zero
            pairs = int(matrix.sum())  # the matrix counts finite months, the classes count cells
            # protocol C3 reports the classes and the matrices as counts and shares of the compared units
            counts[window][group] = {
                "difference_class": dict(classes[window, group]),
                "difference_class_share": {
                    name: count / compared for name, count in classes[window, group].items()
                },
                "confusion_matrix": matrix.tolist(),
                "confusion_matrix_share": (matrix / pairs).tolist() if pairs else None,
            }
    return counts


def compare_cells(
    arrays: dict[str, np.ndarray], scpdsi: np.ndarray, excluded: dict[int, list[str]]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, dict[str, Any]]]]:
    """Per-cell records for every compared cell and window, then their summaries for all cells and by stratum.

    ``scpdsi`` is the library's (month, cell) series over 1901-2025. An excluded cell enters the summaries as NaN,
    so row 16's ``n_units`` is the sample and ``n_units_defined`` the cells compared. The second result counts,
    per window and group, the compared cells in each row 5 class and sums their row 8 matrices (protocol C3:
    counts, never an average class).
    """
    records: list[dict[str, Any]] = []
    n = arrays["cell"].size
    # every column exists before any cell fills it: rows 16 and 17 are reported when no cell is compared
    blank = np.array([np.nan])
    _, undefined = cell_records(blank, blank, cell="", window="")
    columns: dict[tuple[str, int, str], np.ndarray] = {
        (window, row, key): np.full(n, np.nan) for window in WINDOWS for row, key, _ in undefined
    }
    classes: dict[tuple[str, str], collections.Counter[str]] = collections.defaultdict(collections.Counter)
    matrices: dict[tuple[str, str], Any] = collections.defaultdict(int)
    library = scpdsi[PRODUCT_START:]
    for i, cell in enumerate(map(str, arrays["cell"])):
        if i in excluded:
            continue
        for window, months in WINDOWS.items():
            cell_rows, values = cell_records(library[months, i], arrays["product"][months, i], cell=cell, window=window)
            records += cell_rows
            for row, key, value in values:
                columns.setdefault((window, row, key), np.full(n, np.nan))[i] = value
            by_row = {r["row"]: r["values"] for r in cell_rows}
            for group in ("all", str(arrays["stratum"][i])):
                classes[window, group][by_row[5]["class"]] += 1
                matrices[window, group] = matrices[window, group] + by_row[8]["value"]
    strata = arrays["stratum"].astype(str)
    groups = {"all": np.ones(n, dtype=bool)} | {str(s): strata == s for s in dict.fromkeys(strata)}
    scalars = {
        (window, group, row, key): column[members]
        for (window, row, key), column in columns.items()
        for group, members in groups.items()
    }
    return records + summary_records(scalars), c3_counts(classes, matrices, groups)


def _git(*arguments: str) -> str:
    return _provenance._git(ROOT, *arguments)


def preregistration(tag: str | None) -> dict[str, str] | None:
    """The tag and the commit behind it, as REFIMPL-31's study looks them up; None without a tag."""
    if tag is None:
        return None
    # git gets literal arguments only: the requested tag is looked up in its listing, never put in argv.
    # %(*objectname) is the commit behind an annotated tag. %(tag) is the name in the tag object: empty for a
    # lightweight tag, and another tag's name for a lightweight ref that points at that tag's object.
    listing = _git(
        "for-each-ref",
        "--merged=HEAD",
        "--format=%(refname:strip=2) %(objectname) %(*objectname) %(tag)",
        "refs/tags/prereg",
    )
    objects = {name: rest for name, *rest in map(str.split, listing.splitlines())}
    if (found := objects.get(tag)) is None:
        raise SystemExit(f"{tag}: no such tag among the ancestors of HEAD")
    if found[-1] != tag:
        raise SystemExit(f"{tag} is a lightweight tag; the protocol requires an annotated tag")
    return {"tag": tag, "commit": found[1]}


def prereg_tag_argument(value: str) -> str:
    """A ``prereg/1740-N`` tag, rebuilt from its number so no option-like text reaches git."""
    match = re.fullmatch(r"prereg/1740-([1-9]\d*)", value, flags=re.ASCII)
    if match is None:
        raise argparse.ArgumentTypeError(f"expected a tag like prereg/1740-1, not {value!r}")
    return f"prereg/1740-{int(match[1])}"


def _checkout_problems(name: str, harness: dict[str, Any], environment: dict[str, Any]) -> list[str]:
    problems = []
    if harness["git_commit"] != environment["git_commit"]:
        problems.append(f"{name}: made at {harness['git_commit']}, compared at {environment['git_commit']}")
    if harness["git_dirty"]:
        problems.append(f"{name}: made from a modified working tree")
    return problems


def registration_problems(
    runs: dict[str, dict[str, Any] | None], prepared: dict[str, Any], environment: dict[str, Any]
) -> list[str]:
    """Why a comparison cannot be cited against the pre-registration tag; empty when it can.

    ``prepared`` is the record ``prepare`` wrote. ``prepare`` reads the product, so it must come from the
    compared commit too.
    """
    problems = ["comparing from a modified working tree"] if environment["git_dirty"] else []
    problems += _checkout_problems("prepare", prepared["harness"], environment)
    for name, manifest in runs.items():
        if manifest is None:
            problems.append(f"run absent: {name}")
            continue
        problems += _checkout_problems(name, manifest["harness"], environment)
        if manifest["prepared_sha256"] != prepared["prepared_sha256"]:
            problems.append(f"{name}: made from other prepared inputs")
    return problems


def rerun_problems(first: dict[str, Any], second: dict[str, Any]) -> list[str]:
    """Why two runs cannot test H1, which is about one machine, commit and prepared input; empty when they can."""
    problems = [
        f"the runs differ in {key}: {first[key]} and {second[key]}"
        for key in ("prepared_sha256", "harness", "environment")
        if first[key] != second[key]
    ]
    problems += [
        f"{name}: made from a modified working tree"
        for name, manifest in zip(RUN_NAMES, (first, second), strict=True)
        if manifest["harness"]["git_dirty"]
    ]
    return problems


def rerun_hypothesis(runs: dict[str, dict[str, Any] | None]) -> dict[str, Any] | None:
    """H1: the two runs' output digests are identical; None until both runs exist."""
    if any(manifest is None for manifest in runs.values()):
        return None
    digests = {name: manifest["output_sha256"] for name, manifest in runs.items() if manifest is not None}
    return {"output_sha256": digests, "passes": len(set(digests.values())) == 1}


def _run_outputs(work: Path, name: str, digest: str) -> np.ndarray:
    with np.load(work / name / "outputs.npz") as stored:
        outputs = np.stack([stored[output] for output in prototype.OUTPUTS])
    if prototype._digest(outputs) != digest:
        raise SystemExit(f"{work / name / 'outputs.npz'}: not the outputs its manifest records")
    return outputs


def compare(work: Path, prereg_tag: str | None) -> None:
    started_at = _provenance.snapshot(ROOT)
    arrays, digest = load_prepared(work)
    runs = {name: contract.read_json(p) if (p := work / name / MANIFEST_JSON).exists() else None for name in RUN_NAMES}
    first = runs["run-1"]
    if first is None:
        raise SystemExit(f"{work / 'run-1'}: no run to compare")
    environment = _provenance.environment(ROOT)
    prepared = contract.read_json(work / PREPARED_JSON)
    registration = preregistration(prereg_tag)
    if registration is not None and (problems := registration_problems(runs, prepared, environment)):
        raise SystemExit("not reportable against the pre-registration:\n  " + "\n  ".join(problems))
    if first["prepared_sha256"] != digest:
        raise SystemExit("run-1 was made from other prepared inputs")
    if (second := runs["run-2"]) is not None:
        if problems := rerun_problems(first, second):
            raise SystemExit("run-2 does not repeat run-1:\n  " + "\n  ".join(problems))
        _run_outputs(work=work, name="run-2", digest=second["output_sha256"])  # H1 is decided from this digest
    scpdsi = _run_outputs(work, "run-1", first["output_sha256"])[0]
    excluded = exclusions(arrays, first["failures"])
    records, class_counts = compare_cells(arrays, scpdsi, excluded)
    manifest = {
        "prepared": prepared,
        "years": list(YEARS),
        # protocol C6 names these three; a result missing one is not reportable
        "calibration_years": [YEARS[1], YEARS[2]],
        "period_label": "calendar month",
        "output_bound": None,
        "windows": list(WINDOWS),
        "seed": SEED,
        "n_units": int(arrays["cell"].size),
        "n_units_compared": int(arrays["cell"].size - len(excluded)),
        "excluded": {str(arrays["cell"][i]): reasons for i, reasons in excluded.items()},
        "excluded_by_reason": dict(collections.Counter(r for reasons in excluded.values() for r in reasons)),
        "class_counts": class_counts,
        "h1": rerun_hypothesis(runs),
        "compare": environment,
        "runs": runs,
    }
    if _provenance.snapshot(ROOT) != started_at:
        raise SystemExit("the checkout changed during the comparison; nothing written")
    results = work / "results"
    results.mkdir(exist_ok=True)
    (results / "metrics.json").unlink(missing_ok=True)  # written last: it marks a complete set
    contract.write_json(results / MANIFEST_JSON, manifest)
    metrics.write_metrics(
        results / "metrics.json",
        {
            "schema_version": metrics.SCHEMA_VERSION,
            "protocol_version": metrics.PROTOCOL_VERSION,
            "study": "refimpl-47-global-scpdsi",
            "created": datetime.date.today().isoformat(),
            "harness": {key: environment[key] for key in ("git_commit", "git_dirty")},
            "preregistration": registration,
            "manifest_sha256": contract.sha256_file(results / MANIFEST_JSON),
            "records": records,
        },
    )
    print(f"{len(records)} records; {manifest['n_units_compared']} of {manifest['n_units']} cells compared")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "run", "compare"))
    parser.add_argument("--work", required=True, type=contract.path_arg)
    for name in ("pre", "pet", "product", "awc"):
        parser.add_argument(f"--{name}", type=contract.path_arg)
    parser.add_argument("--name", choices=RUN_NAMES)
    parser.add_argument("--prereg-tag", type=prereg_tag_argument)
    arguments = parser.parse_args(argv)
    used = {"prepare": ("pre", "pet", "product", "awc"), "run": ("name",), "compare": ("prereg_tag",)}
    given = [
        f"--{option.replace('_', '-')}"
        for option in ("pre", "pet", "product", "awc", "name", "prereg_tag")
        if option not in used[arguments.command] and getattr(arguments, option) is not None
    ]
    if given:  # an ignored option would let a mistyped file name pass silently
        parser.error(f"{arguments.command} does not take {', '.join(given)}")
    if arguments.command == "prepare":
        paths = {name: getattr(arguments, name) for name in PINNED}
        if missing := [f"--{name}" for name, path in paths.items() if path is None]:
            parser.error(f"prepare needs {', '.join(missing)}")
        prepare(arguments.work, paths)
    elif arguments.command == "run":
        if arguments.name is None:
            parser.error("run needs --name")
        run(arguments.work, arguments.name)
    else:
        compare(arguments.work, arguments.prereg_tag)


if __name__ == "__main__":
    main()
