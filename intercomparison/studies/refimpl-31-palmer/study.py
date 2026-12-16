"""REFIMPL-31 (issue 1633): compare Palmer implementations stage by stage on the climate divisions.

The design and the hypotheses are in
``docs/research/reference-papers/palmer-comparison-prereg.md``.

usage:
    study.py library --work DIR --backend {python,native} [--divisions 0101,...]
    study.py compare --work DIR [--divisions 0101,...] [--prereg-tag prereg/1633-1]

``--work`` holds one directory per run, written by this script (``library-python``,
``library-native``) or by the recipes under ``docs/research/reference-papers/containers``
(work directories ``pdi_f-published``, ``pdi_f-supplied-sp``, ``pdi_f-supplied-dp``,
``jonking93``, ``ktripa``). ``compare`` skips a run that is absent and says so, except that with
``--prereg-tag`` every run must be present, clean, and from the commit being compared, over all
of the divisions. A run whose recorded backend or mode differs from its directory name stops any
comparison.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import re
import subprocess  # nosec B404 # runs only git, with literal arguments and no shell
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "intercomparison"))
sys.path.insert(0, str(ROOT / "docs/research/reference-papers/containers"))
import _provenance  # noqa: E402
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
# every kernel the two public functions and the stage chain dispatch to
NATIVE_KERNELS = (
    "palmer_water_balance", "palmer_k_prime", "palmer_raw_zindex",
    "palmer_pdi", "palmer_wells", "scpdsi_duration_factors",
)  # fmt: skip

Stages = dict[str, np.ndarray]  # stage name -> array whose first axis is the division

INPUT_MANIFEST = "inputs.json"
LIBRARY_PDSI = "library-python/pdsi"
LIBRARY_SCPDSI = "library-python/scpdsi"

# run name -> (lineage.json implementation id, rung)
RUNS = {
    LIBRARY_PDSI: ("climate_indices", "P1"),
    "library-native/pdsi": ("climate_indices", "P1"),
    LIBRARY_SCPDSI: ("climate_indices", "P1"),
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
    (LIBRARY_PDSI, "pdi_f-supplied-dp"),
    (LIBRARY_PDSI, "pdi_f-supplied-sp"),
    (LIBRARY_PDSI, "jonking93"),
    ("library-native/pdsi", LIBRARY_PDSI),
    ("library-native/scpdsi", LIBRARY_SCPDSI),
    (LIBRARY_SCPDSI, "wells-oracle"),
    (LIBRARY_SCPDSI, "ktripa"),
    ("ktripa", "wells-oracle"),
    (LIBRARY_PDSI, "pdi_f-published"),
    (LIBRARY_PDSI, "nclimdiv"),
    ("pdi_f-published", "nclimdiv"),
    ("pdi_f-supplied-dp", "nclimdiv"),
    ("jonking93", "nclimdiv"),
    (LIBRARY_SCPDSI, "nclimdiv"),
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
    # Rust runs only when every NumPy floating-point policy is "ignore" (_native_backend.policy_allows)
    with np.errstate(all="ignore"):
        pdsi, phdi, pmdi, z_public, params = public(precips, pet, awc, START_YEAR, CAL_FIRST, CAL_LAST)
    if params is None:
        raise SystemExit(f"{index}() returned no parameters")
    stages.update(pdsi=pdsi, phdi=phdi, pmdi=pmdi)
    stages["dur"] = np.array([params[key] for key in ("wetm", "wetb", "drym", "dryb")], dtype=np.float64)
    if index == "scpdsi":
        stages["z_final"] = z_public  # after the percentile rescaling passes
    else:
        np.testing.assert_array_equal(z_public, stages["z"])
        # H3: both recursions on this Z with Palmer's national factors (REFIMPL-29)
        factors = palmer.DurationFactors.from_defaults()
        z = stages["z"]
        national = palmer.PdiDurationFactors.from_fitted(factors.wetm, factors.wetb, factors.drym, factors.dryb)
        with np.errstate(all="ignore"):
            pdi = palmer._pdi_recursion(z.reshape(-1, 12, 1), national)
            stages["xrec_wells"] = palmer._wells_recursion(z, factors)[0]
        stages["xrec_pdi"] = pdi.pdsi.reshape(-1)[:MONTHS]
    return stages


def stack(per_division: Sequence[Stages]) -> Stages:
    return {name: np.stack([stages[name] for stages in per_division]) for name in per_division[0]}


class _Recorder:
    """The extension, noting which kernels were reached: a fallback to Python is silent otherwise."""

    def __init__(self, extension: Any) -> None:
        self._extension = extension
        self.called: set[str] = set()

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._extension, name)
        if name not in NATIVE_KERNELS:
            return attribute

        def kernel(*arguments: Any, **keywords: Any) -> Any:
            self.called.add(name)
            return attribute(*arguments, **keywords)

        return kernel


def write_library(work: Path, backend: str, divisions: Sequence[str]) -> None:
    from climate_indices import _native_backend
    from climate_indices.drought import palmer

    started_at = _provenance.snapshot(ROOT)
    recorder = None
    if backend == "native":
        if _native_backend.kernels(_native_backend.EXTENSION, *NATIVE_KERNELS) is None:
            raise SystemExit("no current native extension: build it with `uv run maturin develop --release`")
        recorder = _Recorder(_native_backend.EXTENSION)
    awc = json.loads((ROOT / "tests/fixture/palmer_awc.json").read_text())
    out = work / f"library-{backend}"
    out.mkdir(parents=True, exist_ok=True)
    (out / _provenance.FILENAME).unlink(missing_ok=True)  # written last: marks a complete run
    previous = palmer._native
    palmer._native = recorder
    try:
        for index in ("pdsi", "scpdsi"):
            results = []
            for division in divisions:
                directory = ROOT / "tests/fixture/palmer" / division
                precips = np.load(directory / "precips.npy").astype(np.float64)
                pet = np.load(directory / "pet.npy").astype(np.float64)
                results.append(library_stages(precips, pet, awc[division], index))
            np.savez_compressed(out / f"{index}.npz", **stack(results))
    finally:
        palmer._native = previous
    if recorder is not None and (missing := sorted(set(NATIVE_KERNELS) - recorder.called)):
        raise SystemExit(f"the native run fell back to Python: never called {missing}")
    contract.write_json(out / "divisions.json", {"divisions": list(divisions)})
    _provenance.write(ROOT, out, started_at, backend=backend)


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


def run_directory(name: str, work: Path) -> Path:
    directory = name.partition("/")[0]
    return work / directory / OUTPUT_DIR.get(directory.split("-")[0], "")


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
    run = run_directory(name, work)
    if not (run / _provenance.FILENAME).exists():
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
    if short := [stage for stage, values in stages.items() if len(values) != len(available)]:
        raise SystemExit(f"{run}: {short} do not have one row per division in divisions.json")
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


def _compare_stage(
    x: np.ndarray, y: np.ndarray, stage: str, *, common: dict[str, Any], product: bool
) -> tuple[str, list[dict[str, Any]], list[tuple[int, str, float]]]:
    """One stage of one unit: its difference class, its records, and the (row, key, value) to summarize."""
    options: dict[str, Any] = {"stage": stage}
    edges = PDSI_EDGES if stage in INDEXES else None
    difference = metrics.difference_class(x, y, edges=edges)
    mismatch = metrics.mask_mismatch(x, y)
    records = [
        metrics.record(5, difference, options=options, **common),
        metrics.record(9, mismatch, options=options, **common),
    ]
    scalars: list[tuple[int, str, float]] = [(9, "mask_mismatch", mismatch)]
    measured: list[tuple[int, dict[str, Any]]] = [(4, metrics.pair_agreement(x, y))]
    if stage in INDEXES:
        on_edges = {**options, "edges": list(PDSI_EDGES)}
        shares = metrics.class_change_share(x, y, scale=PDSI_EDGES, drought_codes=metrics.DROUGHT_CODES)
        measured.append((6, shares))
        if product:
            measured.append((7, metrics.category_agreement(x, y, scale=PDSI_EDGES)))
            matrix = metrics.confusion_matrix(x, y, scale=PDSI_EDGES)
            records.append(metrics.record(8, matrix, options=on_edges, **common))
    for row, values in measured:
        row_options = options if row == 4 else {**options, "edges": list(PDSI_EDGES)}
        records.append(metrics.record(row, values, options=row_options, **common))
        scalars += [(row, key, value) for key, value in values.items() if key != "n"]
    return difference["class"], records, scalars


def compare_pair(
    a: Stages,
    b: Stages,
    divisions: Sequence[str],
    *,
    implementations: Sequence[str],
    fields: dict[str, Any],
    product: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Per-unit records, their across-unit summaries, and the attribution for one pair of runs.

    ``product`` marks a pair against an operational product, which adds C3's rows 7 and 8.
    """
    records: list[dict[str, Any]] = []
    attribution: dict[str, Any] = {}
    class_counts: dict[str, collections.Counter[str]] = {}
    stages = comparable_stages(a, b)
    scalars: dict[tuple[int, str, str], list[float]] = {}
    for i, division in enumerate(divisions):
        classes: dict[str, str] = {}
        common = {"implementations": implementations, "unit": division, **fields}
        for stage in stages:
            x, y = a[stage][i], b[stage][i]
            classes[stage], stage_records, values = _compare_stage(x, y, stage, common=common, product=product)
            class_counts.setdefault(stage, collections.Counter())[classes[stage]] += 1
            records += stage_records
            for row, key, value in values:
                scalars.setdefault((row, stage, key), []).append(value)
        attribution[division] = {**attribute(classes), "classes": classes}
    for (row, stage, key), values in scalars.items():
        summary = {"implementations": implementations, "unit": None, **fields}
        options = {"stage": stage, "scalar": key, "of_row": row}
        records.append(metrics.record(16, metrics.across_unit_summary(values), options=options, **summary))
        interval = metrics.median_interval(values, seed=SEED, row=row)  # keyed on the summarized row
        records.append(metrics.record(17, interval, options={**options, "seed": SEED}, **summary))
    return records, {"compared_stages": stages, "class_counts": class_counts, "units": attribution}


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
    # GIT_DIR, GIT_WORK_TREE and friends would point git at another repository
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    result = subprocess.run(  # nosec B603 B607 # git from PATH, literal subcommands, no shell
        ["git", *arguments], cwd=ROOT, env=env, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def prereg_tag_argument(value: str) -> str:
    """A ``prereg/1633-N`` tag, rebuilt from its number so no option-like text reaches git."""
    match = re.fullmatch(r"prereg/1633-([1-9]\d*)", value, flags=re.ASCII)
    if match is None:
        raise argparse.ArgumentTypeError(f"expected a tag like prereg/1633-1, not {value!r}")
    return f"prereg/1633-{int(match[1])}"


def preregistration(tag: str | None) -> dict[str, str] | None:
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


def input_manifest(divisions: Sequence[str]) -> dict[str, Any]:
    """Checksums of every committed input the run reads."""
    base = ROOT / "tests/fixture"
    paths = [base / "palmer_awc.json", base / "nclimdiv/divisions.json"]
    paths += [base / f"nclimdiv/{name}.npy" for name in ("zindex", "pdsi", "phdi", "pmdi")]
    names = ("precips", "pet", "temps", "sczindex", "scpdsi", "scphdi", "scpmdi", "scdurfact")
    paths += [base / "palmer" / d / f"{name}.npy" for d in divisions for name in names]
    return {
        "divisions": list(divisions),
        "calibration_years": [CAL_FIRST, CAL_LAST],
        "inputs": {str(p.relative_to(ROOT)): contract.sha256_file(p) for p in paths},
    }


def run_provenance(work: Path, runs: dict[str, Stages | None]) -> dict[str, Any]:
    """The provenance.json of every run directory read, keyed by directory name."""
    return {
        name.partition("/")[0]: contract.read_json(run_directory(name, work) / _provenance.FILENAME)
        for name, stages in runs.items()
        if stages is not None and name not in ("nclimdiv", "wells-oracle")
    }


def registration_problems(
    runs: dict[str, Stages | None], provenance: dict[str, Any], commit: str, divisions: Sequence[str]
) -> list[str]:
    """Why a comparison cannot be cited against a pre-registration tag; empty when it can."""
    problems = [f"run absent: {name}" for name, stages in runs.items() if stages is None]
    if sorted(divisions) != sorted(registered := all_divisions()):
        problems.append(
            f"compared {len(divisions)} divisions; the registration needs each of the {len(registered)} exactly once"
        )
    for directory, record in provenance.items():
        if record["git_commit"] != commit:
            problems.append(f"{directory}: made at {record['git_commit']}, compared at {commit}")
        if record["git_dirty"]:
            problems.append(f"{directory}: made from a modified working tree")
    return problems


def identity_problems(provenance: dict[str, Any]) -> list[str]:
    """Runs whose recorded configuration is not the one their directory name claims."""
    problems = []
    for directory, record in provenance.items():
        family, _, expected = directory.partition("-")
        field = {"library": "backend", "pdi_f": "mode"}.get(family)
        if field is not None and record.get(field) != expected:
            problems.append(f"{directory}: recorded {field} is {record.get(field)!r}, expected {expected!r}")
    return problems


def _require_unchanged(started_at: str) -> None:
    if (now := _provenance.snapshot(ROOT)) != started_at:
        raise SystemExit(f"the checkout changed during the comparison ({started_at} to {now}); nothing written")


def compare(work: Path, divisions: Sequence[str], prereg_tag: str | None) -> None:
    started_at = _provenance.snapshot(ROOT)
    runs = {name: load_run(name, work, divisions) for name in RUNS}
    provenance = run_provenance(work, runs)
    if problems := identity_problems(provenance):
        raise SystemExit("run directories do not match their configurations:\n  " + "\n  ".join(problems))
    environment = _provenance.environment(ROOT)
    registration = preregistration(prereg_tag)
    if registration is not None:
        problems = registration_problems(runs, provenance, str(environment["git_commit"]), divisions)
        if environment["git_dirty"]:
            problems.append("comparing from a modified working tree")
        if problems:
            raise SystemExit("not reportable against the pre-registration:\n  " + "\n  ".join(problems))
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
            a,
            b,
            divisions,
            implementations=[a_id, b_id],
            fields={"rung": min(a_rung, b_rung)},
            product=reference == "nclimdiv",
        )
        # the implementation ids do not separate a package's two functions or backends
        for record in pair_records:
            record["options"]["pair"] = label
        records += pair_records
    manifest = {
        **input_manifest(divisions),
        "seed": SEED,
        "period_label": "calendar month",
        "output_bound": None,
        "compare": environment,
        "runs": provenance,
        "absent_runs": [name for name, stages in runs.items() if stages is None],
    }
    _require_unchanged(started_at)  # every input has been read and hashed by now
    results = work / "results"
    results.mkdir(parents=True, exist_ok=True)
    # metrics.json is written last and marks a complete set, so no file of an earlier comparison may survive
    for name in ("metrics.json", "attribution.json", INPUT_MANIFEST):
        (results / name).unlink(missing_ok=True)
    contract.write_json(results / INPUT_MANIFEST, manifest)
    library = runs[LIBRARY_PDSI]
    if library is not None:
        attribution["H3 recursion cross-check"] = recursion_crosscheck(library)
    contract.write_json(results / "attribution.json", metrics.jsonable(attribution))
    metrics.write_metrics(
        results / "metrics.json",
        {
            "schema_version": metrics.SCHEMA_VERSION,
            "protocol_version": metrics.PROTOCOL_VERSION,
            "study": "refimpl-31-palmer",
            "created": datetime.date.today().isoformat(),
            "harness": {key: environment[key] for key in ("git_commit", "git_dirty")},
            "preregistration": registration,
            "manifest_sha256": contract.sha256_file(results / INPUT_MANIFEST),
            "records": records,
        },
    )
    print(f"{len(records)} records in {results / 'metrics.json'}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("library", "compare"))
    parser.add_argument("--work", required=True, type=contract.path_arg)
    parser.add_argument("--backend", choices=("python", "native"), default="python")
    parser.add_argument("--divisions", help="comma-separated ids; default: all of divisions.json")
    parser.add_argument("--prereg-tag", type=prereg_tag_argument)
    arguments = parser.parse_args(argv)
    known = all_divisions()
    divisions = arguments.divisions.split(",") if arguments.divisions else known
    if unknown := sorted(set(divisions) - set(known)):
        parser.error(f"unknown divisions: {unknown}")
    if len(set(divisions)) != len(divisions):
        parser.error("a division is listed more than once")
    if arguments.command == "library":
        write_library(arguments.work, arguments.backend, divisions)
    else:
        compare(arguments.work, divisions, arguments.prereg_tag)


if __name__ == "__main__":
    main()
