"""REFIMPL-31 (issue 1633): compare Palmer implementations stage by stage on the climate divisions.

The design and the hypotheses are in
``docs/research/reference-papers/palmer-comparison-prereg.md``.

usage:
    study.py library --work DIR --backend {python,native} [--divisions 0101,...]
    study.py compare --work DIR [--divisions 0101,...] [--prereg-tag prereg/1633-1]

``--work`` holds one directory per run, written by this script (``library-python``,
``library-native``) or by the recipes under ``docs/research/reference-papers/containers``
(work directories ``pdi_f-published``, ``pdi_f-supplied-sp``, ``pdi_f-supplied-dp``,
``jonking93``, ``ktripa``). ``compare`` skips a run that is absent and says so.
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess  # nosec B404 # runs only git, with literal arguments and no shell
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "intercomparison"))
import contract  # noqa: E402
import metrics  # noqa: E402

START_YEAR, CAL_FIRST, CAL_LAST = 1895, 1931, 1990
MONTHS = 1536
SEED = 1633
# Palmer's category boundaries, fixed in the pre-registration; the five classes below -0.5 are drought
PDSI_EDGES = (-4.0, -3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0, 4.0)
INDEXES = ("pdsi", "phdi", "pmdi")
# Attribution order: the first stage of a pair that is not identical or equivalent
STAGES = (
    # water balance
    "pr", "pro", "pl", "r", "tl", "et", "ro",
    # CAFEC coefficients and the departure they produce
    "alpha", "beta", "gamma", "delta", "trat", "d",
    # weighting factors, Z-Index, duration factors
    "kprime", "k", "z", "dur", "z_final",
    # indices
    *INDEXES,
)  # fmt: skip
CLOSE = ("numerically identical", "equivalent")

Stages = dict[str, np.ndarray]  # stage name -> array whose first axis is the division

# run name -> (lineage.json implementation id, rung)
RUNS = {
    "library-python/pdsi": ("climate_indices", "P1"),
    "library-native/pdsi": ("climate_indices", "P1"),
    "library-python/scpdsi": ("climate_indices", "P1"),
    "library-native/scpdsi": ("climate_indices", "P1"),
    "pdi_f-published": ("ncei_pdi_f", "P0"),
    "pdi_f-supplied-sp": ("ncei_pdi_f", "P1"),
    "pdi_f-supplied-dp": ("ncei_pdi_f", "P1"),
    "jonking93": ("jonking93_pdsi", "P1"),
    "ktripa": ("ktripa_scpdsi", "P1"),
    "wells-oracle": ("sibada_scpdsi", "P1"),
    "nclimdiv": ("nclimdiv", "P0"),
}
# where each recipe leaves its outputs, relative to its work directory ``<work>/<run>``
OUTPUT_DIR = {"pdi_f": "run", "jonking93": "out", "ktripa": "out"}
# (package run, reference run); the roles are those of the pre-registration
PAIRS = (
    ("library-python/pdsi", "pdi_f-supplied-dp"),
    ("library-python/pdsi", "pdi_f-supplied-sp"),
    ("library-python/pdsi", "jonking93"),
    ("library-native/pdsi", "library-python/pdsi"),
    ("library-native/scpdsi", "library-python/scpdsi"),
    ("library-python/scpdsi", "wells-oracle"),
    ("library-python/scpdsi", "ktripa"),
    ("ktripa", "wells-oracle"),
    ("library-python/pdsi", "pdi_f-published"),
    ("library-python/pdsi", "nclimdiv"),
    ("pdi_f-published", "nclimdiv"),
    ("pdi_f-supplied-dp", "nclimdiv"),
    ("jonking93", "nclimdiv"),
    ("library-python/scpdsi", "nclimdiv"),
    ("ktripa", "nclimdiv"),
)


def all_divisions() -> list[str]:
    divisions: list[str] = json.loads((ROOT / "tests/fixture/nclimdiv/divisions.json").read_text())
    return divisions


# --- library stages ---------------------------------------------------------


def library_stages(precips: np.ndarray, pet: np.ndarray, awc: float, index: str) -> Stages:
    """Every stage of ``pdsi`` or ``scpdsi`` for one division.

    The indices come from the public function. The earlier stages are read from the private
    functions it calls, in its order; the tests check that this chain reproduces the public Z.
    """
    from climate_indices.drought import palmer

    prepared = palmer._initialize_prepared(precips, pet, awc, START_YEAR, CAL_FIRST, CAL_LAST)
    with np.errstate(all="ignore"):
        palmer._calc_water_balances(prepared)
        palmer._calc_cafec_coefficients(prepared)
        palmer._calc_zindex_factors(prepared)
        _, k_prime = palmer._calc_k_prime_and_dbar(prepared)
        if index == "pdsi":
            palmer._calc_kfactors(prepared)
        else:
            palmer._calc_scpdsi_k_factors(prepared)
        raw_z = palmer._calc_raw_zindex(prepared)
        departure = np.array(
            [
                prepared.precips[y, m] - palmer._calc_cafec_zindex(prepared, raw_z.copy(), y, m)
                for y in range(prepared.n_years)
                for m in range(12)
            ]
        )

    def flat(values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float64).reshape(-1)[:MONTHS]

    stages: Stages = {
        "pr": flat(prepared.prdat),
        "pro": flat(prepared.spdat),
        "pl": flat(prepared.pldat),
        "r": flat(prepared.rdat),
        "tl": flat(prepared.tldat),
        "et": flat(prepared.etdat),
        "ro": flat(prepared.rodat),
        "d": flat(departure),
        "kprime": k_prime.reshape(12),
        "k": prepared.ak.reshape(12),
        "z": flat(raw_z),
    }
    for name in ("alpha", "beta", "gamma", "delta", "trat"):
        stages[name] = getattr(prepared, name).reshape(12)

    public = palmer.pdsi if index == "pdsi" else palmer.scpdsi
    pdsi, phdi, pmdi, z_public, params = public(precips, pet, awc, START_YEAR, CAL_FIRST, CAL_LAST)
    assert params is not None
    stages.update(pdsi=pdsi, phdi=phdi, pmdi=pmdi)
    stages["dur"] = np.array([params[key] for key in ("wetm", "wetb", "drym", "dryb")], dtype=np.float64)
    if index == "scpdsi":
        stages["z_final"] = z_public  # after the percentile rescaling passes
    else:
        np.testing.assert_array_equal(z_public, stages["z"])
        # H3: both recursions on this Z with Palmer's national factors (REFIMPL-29)
        factors = palmer.DurationFactors.from_defaults()
        z = stages["z"]
        pdi = palmer._pdi_recursion(
            z.reshape(-1, 12, 1),
            palmer.PdiDurationFactors.from_fitted(factors.wetm, factors.wetb, factors.drym, factors.dryb),
        )
        stages["xrec_pdi"] = pdi.pdsi.reshape(-1)[:MONTHS]
        stages["xrec_wells"] = palmer._wells_recursion(z, factors)[0]
    return stages


def stack(per_division: Sequence[Stages]) -> Stages:
    return {name: np.stack([stages[name] for stages in per_division]) for name in per_division[0]}


def write_library(work: Path, backend: str, divisions: Sequence[str]) -> None:
    from climate_indices import _native_backend
    from climate_indices.drought import palmer

    if backend == "native" and _native_backend.EXTENSION is None:
        raise SystemExit("no native extension: build it with `uv run maturin develop --release`")
    palmer._native = _native_backend.EXTENSION if backend == "native" else None
    awc = json.loads((ROOT / "tests/fixture/palmer_awc.json").read_text())
    out = work / f"library-{backend}"
    out.mkdir(parents=True, exist_ok=True)
    for index in ("pdsi", "scpdsi"):
        results = []
        for division in divisions:
            directory = ROOT / "tests/fixture/palmer" / division
            precips = np.load(directory / "precips.npy").astype(np.float64)
            pet = np.load(directory / "pet.npy").astype(np.float64)
            results.append(library_stages(precips, pet, awc[division], index))
        np.savez_compressed(out / f"{index}.npz", **stack(results))
    contract.write_json(out / "divisions.json", {"divisions": list(divisions)})


# --- comparator loaders -----------------------------------------------------


def _fixed_width(path: Path, id_columns: int) -> dict[int, list[list[float]]]:
    """pdi.f's widened records: ``id_columns`` of id and year or month, then 20-column values."""
    rows: dict[int, list[list[float]]] = {}
    for line in path.read_text().splitlines():
        values = [float(line[i : i + 20]) for i in range(id_columns, len(line), 20)]
        rows.setdefault(int(line[:4]), []).append(values)
    return rows


def load_pdi_f_supplied(run: Path, divisions: Sequence[str]) -> Stages:
    """An instrumented run: monthly units 21-39 and the coefficient unit 20 (instrument.py)."""
    units = {"pmdi": 21, "pdsi": 22, "z": 23, "phdi": 24, "pro": 32, "pe": 33, "pl": 34, "pr": 35,
             "r": 36, "tl": 37, "et": 38, "ro": 39}  # fmt: skip
    stages: Stages = {}
    for name, unit in units.items():
        rows = _fixed_width(run / f"fort.{unit}", 9)
        values = np.array([np.ravel(rows[int(d)]) for d in divisions])
        stages[name] = np.where(values <= -99.0, np.nan, values)
    # ALP BET GAM DEL AK, nine calibration means, AKHAT DBAR TRAT
    rows = _fixed_width(run / "fort.20", 7)
    table = np.array([rows[int(d)] for d in divisions])
    for name, column in (("alpha", 0), ("beta", 1), ("gamma", 2), ("delta", 3), ("k", 4), ("kprime", 14), ("trat", 16)):
        stages[name] = table[:, :, column]
    stages["d"] = stages["z"] / np.tile(stages["k"], (1, MONTHS // 12))
    return stages


def load_pdi_f_published(run: Path, divisions: Sequence[str]) -> Stages:
    """The unpatched program: four indices printed with two decimals in 7-column fields."""
    stages: Stages = {}
    for name, unit in (("pmdi", 21), ("pdsi", 22), ("z", 23), ("phdi", 24)):
        rows: dict[int, list[float]] = {}
        for line in (run / f"fort.{unit}").read_text().splitlines():
            rows.setdefault(int(line[:4]), []).extend(float(line[9 + 7 * i : 16 + 7 * i]) for i in range(12))
        values = np.array([rows[int(d)] for d in divisions])
        stages[name] = np.where(values <= -99.0, np.nan, values)
    return stages


def load_jonking93(run: Path) -> Stages:
    names = {"pdsi": "X", "pmdi": "Xm", "z": "Z", "pr": "pr", "pro": "pro", "pl": "ploss", "d": "D",
             "alpha": "alpha", "beta": "beta", "gamma": "gamma", "delta": "delta", "kprime": "Kprime",
             "k": "K", "trat": "trat"}  # fmt: skip
    return {stage: np.atleast_2d(np.loadtxt(run / f"supplied_pe_{file}.txt")) for stage, file in names.items()}


def load_npz(path: Path) -> Stages:
    with np.load(path) as data:
        return dict(data)


def load_fixtures(root: Path, arrays: dict[str, str], divisions: Sequence[str]) -> Stages:
    return {
        stage: np.stack([np.load(root / d / f"{name}.npy").astype(np.float64) for d in divisions])
        for stage, name in arrays.items()
    }


def load_nclimdiv(divisions: Sequence[str]) -> Stages:
    directory = ROOT / "tests/fixture/nclimdiv"
    rows = [all_divisions().index(d) for d in divisions]
    return {
        stage: np.load(directory / f"{name}.npy")[rows]  # stays float32 for classification
        for stage, name in (("z", "zindex"), ("pdsi", "pdsi"), ("phdi", "phdi"), ("pmdi", "pmdi"))
    }


def _run_divisions(directory: Path) -> list[str]:
    document = contract.read_json(directory / "divisions.json")
    divisions: list[str] = document["divisions"]
    return divisions


def load_run(name: str, work: Path, divisions: Sequence[str]) -> Stages | None:
    """The stages of one run in ``divisions`` order, or None when the run is absent."""
    if name == "nclimdiv":
        return load_nclimdiv(divisions)
    if name == "wells-oracle":
        oracle = load_fixtures(
            ROOT / "tests/fixture/palmer",
            {"z_final": "sczindex", "pdsi": "scpdsi", "phdi": "scphdi", "pmdi": "scpmdi", "dur": "scdurfact"},
            divisions,
        )
        return oracle
    directory, _, index = name.partition("/")
    run = work / directory / OUTPUT_DIR.get(directory.split("-")[0], "")
    if not (run / "divisions.json").exists():
        return None
    available = _run_divisions(run)
    missing = sorted(set(divisions) - set(available))
    if missing:
        raise SystemExit(f"{run}: has no divisions {missing[:5]}")
    rows = [available.index(d) for d in divisions]
    if directory.startswith("library-"):
        stages = load_npz(run / f"{index}.npz")
    elif directory == "pdi_f-published":
        return load_pdi_f_published(run, divisions)
    elif directory.startswith("pdi_f-"):
        return load_pdi_f_supplied(run, divisions)
    elif directory == "jonking93":
        stages = load_jonking93(run)
    else:
        stages = load_npz(run / "stages.npz")
    return {stage: values[rows] for stage, values in stages.items()}


# --- comparison -------------------------------------------------------------


def comparable_stages(a: Stages, b: Stages) -> list[str]:
    return [stage for stage in STAGES if stage in a and stage in b]


def attribute(classes: dict[str, str]) -> dict[str, Any]:
    """The first compared stage that differs, and whether a final index differs materially."""
    first = next((s for s in STAGES if s in classes and classes[s] not in CLOSE), None)
    final = [
        s for s in INDEXES if classes.get(s) not in (None, *CLOSE, "below reporting precision", metrics.NO_OVERLAP)
    ]
    return {"first_differing_stage": first, "final_above_reporting_precision": final}


def compare_pair(
    a: Stages, b: Stages, divisions: Sequence[str], *, implementations: Sequence[str], fields: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Per-unit records and per-unit attribution for one pair of runs."""
    records: list[dict[str, Any]] = []
    attribution: dict[str, Any] = {}
    stages = comparable_stages(a, b)
    scalars: dict[tuple[str, str], list[float]] = {}
    for i, division in enumerate(divisions):
        classes: dict[str, str] = {}
        for stage in stages:
            x, y = a[stage][i], b[stage][i]
            edges = PDSI_EDGES if stage in INDEXES else None
            difference = metrics.difference_class(x, y, edges=edges)
            classes[stage] = difference["class"]
            common = {"implementations": implementations, "unit": division, **fields}
            options = {"stage": stage}
            records.append(metrics.record(5, difference, options=options, **common))
            records.append(metrics.record(9, metrics.mask_mismatch(x, y), options=options, **common))
            agreement = metrics.pair_agreement(x, y)
            records.append(metrics.record(4, agreement, options=options, **common))
            for key in ("rmse", "max_abs"):
                scalars.setdefault((stage, key), []).append(agreement[key])
            if stage in INDEXES:
                shares = metrics.class_change_share(x, y, scale=PDSI_EDGES, drought_codes=metrics.DROUGHT_CODES)
                records.append(metrics.record(6, shares, options={**options, "edges": list(PDSI_EDGES)}, **common))
        attribution[division] = {**attribute(classes), "classes": classes}
    for (stage, key), values in scalars.items():
        row = 4  # both scalars are row 4 outputs, which keys the bootstrap stream
        summary = {"implementations": implementations, "unit": None, **fields}
        options = {"stage": stage, "scalar": key}
        records.append(metrics.record(16, metrics.across_unit_summary(values), options=options, **summary))
        interval = metrics.median_interval(values, seed=SEED, row=row)
        records.append(metrics.record(17, interval, options={**options, "seed": SEED}, **summary))
    return records, {"compared_stages": stages, "units": attribution}


def recursion_crosscheck(library: Stages) -> dict[str, float]:
    """H3: months on which the two recursions disagree (|difference| > 1e-9) on one Z series."""
    difference = np.abs(library["xrec_pdi"] - library["xrec_wells"])
    finite = np.isfinite(difference)
    return {
        "months": int(finite.sum()),
        "disagreeing": int((difference[finite] > 1e-9).sum()),
        "share": float((difference[finite] > 1e-9).mean()),
        "max_abs": float(difference[finite].max()),
    }


def _git(*arguments: str) -> str:
    result = subprocess.run(  # nosec B603 B607 # git from PATH, literal subcommands, no shell
        ["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def preregistration(tag: str | None) -> dict[str, str] | None:
    if tag is None:
        return None
    commit = _git("rev-parse", f"refs/tags/{tag}^{{commit}}")
    _git("merge-base", "--is-ancestor", commit, "HEAD")
    return {"tag": tag, "commit": commit}


def input_manifest(divisions: Sequence[str]) -> dict[str, Any]:
    """Checksums of every committed input the run reads."""
    base = ROOT / "tests/fixture"
    paths = [base / "palmer_awc.json", base / "nclimdiv/divisions.json"]
    paths += [base / f"nclimdiv/{name}.npy" for name in ("zindex", "pdsi", "phdi", "pmdi")]
    paths += [base / "palmer" / d / f"{name}.npy" for d in divisions for name in ("precips", "pet", "temps")]
    return {
        "divisions": list(divisions),
        "calibration_years": [CAL_FIRST, CAL_LAST],
        "inputs": {str(p.relative_to(ROOT)): contract.sha256_file(p) for p in paths},
    }


def compare(work: Path, divisions: Sequence[str], prereg_tag: str | None) -> None:
    runs = {name: load_run(name, work, divisions) for name in RUNS}
    records: list[dict[str, Any]] = []
    attribution: dict[str, Any] = {}
    for package, reference in PAIRS:
        label = f"{package} vs {reference}"
        a, b = runs[package], runs[reference]
        if a is None or b is None:
            print(f"skipped (run absent): {label}")
            continue
        (a_id, a_rung), (b_id, b_rung) = RUNS[package], RUNS[reference]
        pair_records, attribution[label] = compare_pair(
            a, b, divisions, implementations=[a_id, b_id], fields={"rung": min(a_rung, b_rung)}
        )
        # the implementation ids do not separate a package's two functions or backends
        for record in pair_records:
            record["options"]["pair"] = label
        records += pair_records
    results = work / "results"
    results.mkdir(parents=True, exist_ok=True)
    manifest = input_manifest(divisions)
    contract.write_json(results / "inputs.json", manifest)
    metrics.write_metrics(
        results / "metrics.json",
        {
            "schema_version": metrics.SCHEMA_VERSION,
            "protocol_version": metrics.PROTOCOL_VERSION,
            "study": "refimpl-31-palmer",
            "created": datetime.date.today().isoformat(),
            "harness": {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain"))},
            "preregistration": preregistration(prereg_tag),
            "manifest_sha256": contract.sha256_file(results / "inputs.json"),
            "records": records,
        },
    )
    library = runs["library-python/pdsi"]
    if library is not None:
        attribution["H3 recursion cross-check"] = recursion_crosscheck(library)
    contract.write_json(results / "attribution.json", metrics.jsonable(attribution))
    print(f"{len(records)} records in {results / 'metrics.json'}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("library", "compare"))
    parser.add_argument("--work", required=True, type=contract.path_arg)
    parser.add_argument("--backend", choices=("python", "native"), default="python")
    parser.add_argument("--divisions", help="comma-separated ids; default: all of divisions.json")
    parser.add_argument("--prereg-tag")
    arguments = parser.parse_args(argv)
    known = all_divisions()
    divisions = arguments.divisions.split(",") if arguments.divisions else known
    if unknown := sorted(set(divisions) - set(known)):
        parser.error(f"unknown divisions: {unknown}")
    if arguments.command == "library":
        write_library(arguments.work, arguments.backend, divisions)
    else:
        compare(arguments.work, divisions, arguments.prereg_tag)


if __name__ == "__main__":
    main()
