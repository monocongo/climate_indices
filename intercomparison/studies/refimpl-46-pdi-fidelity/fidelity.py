"""REFIMPL-46 (issue 1661): the standard Palmer path against NCEI's pdi.f, month by month.

It reuses the REFIMPL-31 harness (``../refimpl-31-palmer``): the recipe that builds ``pdi.f``, its loaders, the
library's stage chain and the one-process-per-division runner.

usage:
    fidelity.py library OUT.npz --revision SHA [--stages]
        pdsi() of whichever ``climate_indices`` is imported, on the Python backend, for the 344 divisions.
        ``--stages`` also records every stage (the checkout's own code only). An earlier revision is run with
        ``PYTHONPATH=<its extracted src>`` and no ``-I``, so that the extracted tree is the one imported.
    fidelity.py compare --work DIR [--results DIR] [--allow-dirty]
        needs, in DIR: pdi_f-supplied-dp and pdi_f-supplied-sp (containers/palmer-ncei-pdi/run.sh) and
        library/{R0,R1,R2,R3,main}.npz (the ``library`` subcommand); runs both pdi.f builds once per division;
        writes RESULTS/fidelity.json. Without ``--allow-dirty`` it refuses a checkout that has uncommitted files;
        with it, it still refuses modified fixtures.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refimpl-31-palmer"))
import exploratory  # noqa: E402
import study  # noqa: E402

TOLERANCE = exploratory.TOLERANCE  # 1e-6, the protocol's "equivalent"
END = exploratory.END  # the last 24 months, where a spell can still be pending
REPORTING = 0.005  # half of the two-decimal reporting precision of protocol.md: a change a reader could see
DOUBLE, SINGLE = exploratory.DOUBLE, exploratory.SINGLE
INDEXES = study.INDEXES
RESULTS = Path(__file__).resolve().parent / "results"
# Earlier revisions, oldest first: the label, the commit, and the change that took the previous one to it.
# R0 is the first parent of the merge of #1685; the fixes then merged in this order.
CHAIN = (
    ("R0", "394c23fa4d517e47b16489529c0682c744e7e4dd", "before #1665 (after #1664)"),
    ("R1", "0f37cefad378dc0bac78733e4c13b9cf6f481069", "#1665 (stale k8max re-flush)"),
    ("R2", "0fb9c78a95eac958471d9ae5353e7fe5e33e7aa0", "#1662 (PMDI tie)"),
    ("R3", "4aadaa0ae26bec54050d7a1f7cbbe20516cfa931", "#1666 (pending-month PMDI)"),
)
# The digest `source_sha256` gives for `git archive <commit> src` of each revision above. A tree extracted from another
# commit, or edited, has another digest, so `compare` can tell the label's commit from a mislabelled directory.
SOURCE_SHA256 = {
    "R0": "1aabd51e7c445aee8ea102a05e9e0198597219fef75f51c042a8d64ba5b4ac32",
    "R1": "f2225153a45e885abb5fdb936abf63c5a5e109e00e095ab26aee244b069c3a89",
    "R2": "123ab5adfbb7df1bb7b8f4c7ba094566a606d8b4020fc4bc69104716a1bd6577",
    "R3": "58b85c438534cfc1eeb08e89c170f023efff24587a381d8d75ff824a9ab1e78f",
}
LATER = "later changes on main"
UNATTRIBUTED = "unattributed"


# --- the library runs -------------------------------------------------------


def source_sha256(package: Path) -> str:
    """Digest of the package's Python source: relative names and contents, not bytecode caches or extensions.

    ``_provenance.artifact_sha256`` hashes every file, so the ``__pycache__`` that a run writes into the tree
    would make two extractions of one commit differ.
    """
    digest = hashlib.sha256()
    for entry in sorted(package.rglob("*.py")):
        digest.update(entry.relative_to(package).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(entry.read_bytes()).digest())
    return digest.hexdigest()


def fixtures_modified() -> bool:
    """Whether anything under tests/fixture, which every run reads, differs from HEAD. --allow-dirty covers code only."""
    return bool(study._provenance._git(study.ROOT, "status", "--porcelain", "--", "tests/fixture"))


def run_library(out: Path, revision: str, with_stages: bool) -> None:
    import climate_indices
    from climate_indices.drought import palmer

    palmer._native = None  # the Python backend; Rust is bit-identical to it (#1636)
    environment = study._provenance.environment(study.ROOT)
    modified = fixtures_modified()  # before the reads; checked again after them
    awc = json.loads((study.ROOT / "tests/fixture/palmer_awc.json").read_text())
    rows: list[study.Stages] = []
    for division in study.all_divisions():
        directory = study.ROOT / "tests/fixture/palmer" / division
        precips = np.load(directory / "precips.npy").astype(np.float64)
        pet = np.load(directory / "pet.npy").astype(np.float64)
        if with_stages:
            rows.append(study.library_stages(precips, pet, awc[division], "pdsi"))
            continue
        with np.errstate(all="ignore"):
            pdsi, phdi, pmdi, z, _ = palmer.pdsi(
                precips, pet, awc[division], study.START_YEAR, study.CAL_FIRST, study.CAL_LAST
            )
        rows.append({"pdsi": pdsi, "phdi": phdi, "pmdi": pmdi, "z": z})
    package = Path(climate_indices.__file__).resolve().parent
    meta = {
        "revision": revision,
        "package": str(package),
        "source_sha256": source_sha256(package),
        "git_commit": environment["git_commit"],
        "git_dirty": environment["git_dirty"],
        "fixtures_modified": modified or fixtures_modified(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, _meta=np.array(json.dumps(meta)), **study.stack(rows))


def load_library(path: Path) -> tuple[study.Stages, dict[str, Any]]:
    with np.load(path) as data:
        stages = {name: data[name] for name in data.files if name != "_meta"}
        meta: dict[str, Any] = json.loads(str(data["_meta"]))
    return stages, meta


# --- measures ---------------------------------------------------------------


def differing(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Months that differ by more than TOLERANCE; a value on one side only is a difference."""
    with np.errstate(invalid="ignore"):
        return (np.isnan(a) != np.isnan(b)) | (np.abs(a - b) > TOLERANCE)


def _gap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The absolute difference where both are finite, else 0."""
    both = np.isfinite(a) & np.isfinite(b)
    return np.abs(np.where(both, a, 0.0) - np.where(both, b, 0.0))


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    """The largest absolute difference where both are finite."""
    return float(np.max(_gap(a, b), initial=0.0))


def attribute(reference: np.ndarray, steps: Sequence[tuple[str, np.ndarray]]) -> dict[str, list[tuple[int, int]]]:
    """Name the step that started each difference between the last of ``steps`` and ``reference``.

    ``steps`` runs oldest first as (name of the change that produced it, array); the first name is not used.
    A month that differs from ``reference`` at the end belongs to the step where its unbroken run of
    differences began. A run that reaches the first array never matched, and is UNATTRIBUTED.
    Months are (division row, month index); an array row is one division.
    """
    bad = np.stack([differing(reference, array) for _, array in steps])
    length = np.cumprod(bad[::-1], axis=0).sum(axis=0)  # differing steps in a row, counting back from the last
    start = len(steps) - length
    named: dict[str, list[tuple[int, int]]] = {}
    for row, month in zip(*np.nonzero(length), strict=True):
        label = UNATTRIBUTED if start[row, month] == 0 else steps[start[row, month]][0]
        named.setdefault(label, []).append((int(row), int(month)))
    return named


def _bounds(a: np.ndarray, b: np.ndarray, divisions: Sequence[str]) -> dict[str, Any]:
    """The largest difference in each division, summarized over divisions."""
    per_division = np.max(_gap(a, b), axis=1)
    return {
        "max_abs": float(per_division.max()),
        "worst_division": divisions[int(per_division.argmax())],
        "median_over_divisions": float(np.median(per_division)),
        "divisions_over_tolerance": int((per_division > TOLERANCE).sum()),
        "months_over_tolerance": int(differing(a, b).sum()),
        "months_over_reporting_precision": int((_gap(a, b) > REPORTING).sum()),
        "mask_mismatch": int((np.isnan(a) != np.isnan(b)).sum()),
    }


def _stage_table(library: study.Stages, reference: study.Stages) -> dict[str, Any]:
    return {
        stage: {
            "max_abs": max_abs(library[stage], reference[stage]),
            "months_over_tolerance": int(differing(library[stage], reference[stage]).sum()),
            "mask_mismatch": int((np.isnan(library[stage]) != np.isnan(reference[stage])).sum()),
        }
        for stage in study.comparable_stages(library, reference)
    }


def _by_revision(arrays: dict[str, np.ndarray], reference: np.ndarray) -> dict[str, Any]:
    out = {}
    for label, array in arrays.items():
        bad = differing(array, reference)
        out[label] = {
            "months": int(bad.sum()),
            "months_in_last_24": int(bad[:, -END:].sum()),
            "divisions": int(bad.any(axis=1).sum()),
            "max_abs": max_abs(array, reference),
            "mask_mismatch": int((np.isnan(array) != np.isnan(reference)).sum()),
        }
    return out


def _stepwise(libraries: Sequence[tuple[str, str, np.ndarray]]) -> list[dict[str, Any]]:
    """How much each library revision's own output changed from the one before it.

    ``libraries`` runs oldest first as (label, the change that produced it, array). Attribution only says where a
    difference from pdi.f began; this says whether a step changed the value of any month at all.
    """
    return [
        {
            "from": before[0],
            "to": after[0],
            "change": after[1],
            "months_changed": int(differing(before[2], after[2]).sum()),
            "max_abs_change": max_abs(before[2], after[2]),
        }
        for before, after in zip(libraries, libraries[1:], strict=False)
    ]


def recursion_on_own_z(stages: study.Stages) -> dict[str, Any]:
    """The library's spell recursion, run on one pdi.f build's own Z series, against that build's PDSI.

    A difference left over is the recursion's, not the Z-Index's: the Z series is the same on both sides.
    """
    from climate_indices.drought import palmer

    palmer._native = None
    factors = palmer.DurationFactors.from_defaults()
    national = palmer.PdiDurationFactors.from_fitted(factors.wetm, factors.wetb, factors.drym, factors.dryb)
    with np.errstate(all="ignore"):
        ours = np.stack(
            [
                palmer._pdi_recursion(z.reshape(-1, 12, 1), national).pdsi.reshape(-1)[: study.MONTHS]
                for z in stages["z"]
            ]
        )
    bad = differing(ours, stages["pdsi"])
    gap = _gap(ours, stages["pdsi"])
    return {
        "months": int(bad.sum()),
        "months_in_last_24": int(bad[:, -END:].sum()),
        "months_before_last_24": int(bad[:, :-END].sum()),
        "divisions": int(bad.any(axis=1).sum()),
        "max_abs": float(gap.max()),
        "months_over_reporting_precision_before_last_24": int((gap[:, :-END] > REPORTING).sum()),
        "max_abs_before_last_24": float(gap[:, :-END].max()),
        "median_before_last_24": float(np.median(gap[:, :-END])),
    }


def first_visible_difference(a: study.Stages, b: study.Stages, division: int) -> dict[str, Any]:
    """Where one division's PDSI first and last differs by more than REPORTING, and how far Z differs at the first."""
    gap = _gap(a["pdsi"][division], b["pdsi"][division])
    over = np.nonzero(gap > REPORTING)[0]
    out: dict[str, Any] = {
        "months_over_reporting_precision": int(over.size),
        "max_z_difference_in_division": float(_gap(a["z"][division], b["z"][division]).max()),
    }
    if over.size:
        first, last = int(over[0]), int(over[-1])
        out |= {
            "first_year": study.START_YEAR + first // 12,
            "first_month": first % 12 + 1,
            "last_year": study.START_YEAR + last // 12,
            "last_month": last % 12 + 1,
            "consecutive": bool(last - first + 1 == over.size),
            "z_difference_there": float(abs(a["z"][division][first] - b["z"][division][first])),
        }
    return out


def first_spell_state_difference(series: dict[str, np.ndarray]) -> dict[str, Any] | None:
    """Step the library's spell recursion on two named Z series; the first month the spell state differs.

    The state compared is the number of pending months, the sign of X3 and whether ``|X3|`` exceeds 0.5. It is
    not the branch the recursion took: a different branch that leaves those three alone is not reported.

    Each series reports the state after that month: months still pending, X3, PV, Ze, and the end probability
    ``PV / Q * 100`` (before it is clamped to 100) when the month reached statement 190.
    """
    from climate_indices.drought import _palmer_pdi, palmer

    palmer._native = None
    factors = palmer.DurationFactors.from_defaults()
    national = palmer.PdiDurationFactors.from_fitted(factors.wetm, factors.wetb, factors.drym, factors.dryb)

    def trace(z: np.ndarray) -> list[dict[str, Any]]:
        state = _palmer_pdi._initialize_state(z.reshape(-1, 12, 1))
        rows = []
        for month in range(z.size):
            pro_before, v_before = float(state.pro[0]), float(state.v[0])
            with np.errstate(all="ignore"):
                _palmer_pdi._advance_month(national, state, month // 12, month % 12)
            pv, ze, x3 = float(state.pv[0]), float(state.ze[0]), float(state.x3[0])
            q = ze if pro_before == 100 else ze + v_before
            rows.append(
                {
                    "pending_months": int(state.k8[0]),
                    "x3": x3,
                    "pv": pv,
                    "ze": ze,
                    "end_probability_percent": pv / q * 100 if ze != 0 and q != 0 else None,
                    "z": float(z[month]),
                }
            )
        return rows

    def spell(row: dict[str, Any]) -> tuple[Any, ...]:
        return (row["pending_months"], float(np.sign(row["x3"])), abs(row["x3"]) > 0.5)

    (name_a, z_a), (name_b, z_b) = series.items()
    rows_a, rows_b = trace(z_a), trace(z_b)
    month = next((m for m, (ra, rb) in enumerate(zip(rows_a, rows_b, strict=True)) if spell(ra) != spell(rb)), None)
    if month is None:
        return None
    return {
        "year": study.START_YEAR + month // 12,
        "month": month % 12 + 1,
        name_a: rows_a[month],
        name_b: rows_b[month],
    }


# --- the pdi.f runs ---------------------------------------------------------


def per_process(work: Path, name: str, divisions: Sequence[str]) -> study.Stages:
    """One process per division, as exploratory.pdi_per_process does."""
    run = study.run_directory(name, work)
    executable, soil = run / "pdi", run / "../upstream/soilcnst_div.asc"

    def one(division: str) -> study.Stages:
        return exploratory._one_process(executable, soil, run / exploratory.FORT14, division)

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(one, divisions))
    return {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}


def _check_run(work: Path, name: str, commit: str, mode: str) -> dict[str, Any]:
    run = study.run_directory(name, work)
    record: dict[str, Any] = study.contract.read_json(run / study._provenance.FILENAME)
    problems = [
        f"{name}: {what}"
        for what, ok in (
            (f"made at {record['git_commit']}, compared at {commit}", record["git_commit"] == commit),
            ("made from a modified working tree", not record["git_dirty"]),
            (f"recorded mode {record.get('mode')!r}, expected {mode!r}", record.get("mode") == mode),
        )
        if not ok
    ]
    # the files each per-division process reads, not only the digest the run recorded
    problems += [f"{name}: {what}" for what in exploratory.soil_problems(run, record["soilcnst_sha256"])]
    if problems:
        raise SystemExit("not a run of this checkout:\n  " + "\n  ".join(problems))
    return record


# --- the comparison ---------------------------------------------------------


def _check_library_runs(
    loaded: dict[str, tuple[study.Stages, dict[str, Any]]], wanted: dict[str, str], commit: str, dirty: bool
) -> None:
    """Refuse library runs of other revisions, or made from another state of this checkout.

    Whichever source a run imports, it reads the fixtures and the division order from this checkout.
    A run that read modified fixtures, or did not record whether it did, is refused.
    """
    problems = [
        f"{label}: recorded revision {meta['revision']}, expected {wanted[label]}"
        for label, (_, meta) in loaded.items()
        if meta["revision"] != wanted[label]
    ]
    problems += [
        f"{label}: made from another state of the checkout"
        for label, (_, meta) in loaded.items()
        if meta["git_commit"] != commit or meta["git_dirty"] != dirty
    ]
    problems += [
        f"{label}: read fixtures that differ from the commit"
        for label, (_, meta) in loaded.items()
        if meta.get("fixtures_modified", True)
    ]
    if problems:
        raise SystemExit("the library runs are not the chain:\n  " + "\n  ".join(problems))


def _library_source_problems(
    loaded: dict[str, tuple[study.Stages, dict[str, Any]]], pinned: dict[str, str]
) -> list[str]:
    """Why a library run did not import the source its label names."""
    problems: list[str] = []
    sources = {label: meta["source_sha256"] for label, (_, meta) in loaded.items()}
    if len(set(sources.values())) != len(sources):
        problems.append("two library runs imported the same source tree")
    for label, (_, meta) in loaded.items():
        package = Path(meta["package"])
        if label == "main":
            expected = study.ROOT / "src" / "climate_indices"
            if package != expected:
                problems.append(f"main imported {package}, not this checkout's {expected}")
            elif source_sha256(package) != meta["source_sha256"]:
                problems.append("main: this checkout's source is not the source that was run")
        elif package.parts[-3:] != (label, "src", "climate_indices"):
            problems.append(f"{label}: imported {package}, not an extracted {label}/src/climate_indices")
        elif meta["source_sha256"] != pinned[label]:
            problems.append(f"{label}: the source that was run is not the source of its commit")
    return problems


def _check_inputs(
    loaded: dict[str, tuple[study.Stages, dict[str, Any]]],
    records: dict[str, dict[str, Any]],
    digests: dict[str, str],
    stage_names: set[str],
    pinned: dict[str, str] = SOURCE_SHA256,
) -> None:
    """Refuse library runs and pdi.f runs that are not what the report says they are."""
    problems = _library_source_problems(loaded, pinned)
    for name, digest in digests.items():
        if digest != records[name]["pdi_executable_sha256"]:
            problems.append(f"{name}: the executable run is not the one its provenance names")
    for key in ("pdi_f_sha256", "soilcnst_sha256"):
        if records[DOUBLE][key] != records[SINGLE][key]:
            problems.append(f"the two pdi.f builds used different {key}")
    if missing := sorted(stage_names - set(loaded["main"][0])):
        problems.append(f"main: stages {missing} are absent (run `library` with --stages)")
    if problems:
        raise SystemExit("the inputs are not the chain:\n  " + "\n  ".join(problems))


def compare(work: Path, results: Path, allow_dirty: bool) -> dict[str, Any]:
    started_at = study._provenance.snapshot(study.ROOT)
    harness = study._provenance.environment(study.ROOT)
    if harness["git_dirty"] and not allow_dirty:
        raise SystemExit("the checkout has uncommitted files; commit them first, or pass --allow-dirty")
    if fixtures_modified():
        raise SystemExit("tests/fixture differs from HEAD, which every run reads; --allow-dirty covers code only")
    commit = str(harness["git_commit"])
    divisions = study.all_divisions()
    records = {
        DOUBLE: _check_run(work, DOUBLE, commit, "supplied-dp"),
        SINGLE: _check_run(work, SINGLE, commit, "supplied-sp"),
    }
    registered = {name: study.load_run(name, work, divisions) for name in (DOUBLE, SINGLE)}
    if registered[DOUBLE] is None or registered[SINGLE] is None:
        raise SystemExit("a pdi.f run is absent")
    double_registered, single_registered = registered[DOUBLE], registered[SINGLE]
    loaded = {label: load_library(work / "library" / f"{label}.npz") for label in (*(c[0] for c in CHAIN), "main")}
    wanted = {**{label: revision for label, revision, _ in CHAIN}, "main": commit}
    _check_library_runs(loaded, wanted, commit, harness["git_dirty"])
    digest_double, digest_single = (
        study.contract.sha256_file(study.run_directory(name, work) / "pdi") for name in (DOUBLE, SINGLE)
    )
    _check_inputs(
        loaded,
        records,
        {DOUBLE: digest_double, SINGLE: digest_single},
        set(double_registered) - {"pe"},  # the library takes PE as an input
    )
    # after every check: a refused input costs no pdi.f process
    each_double, each_single = (per_process(work, name, divisions) for name in (DOUBLE, SINGLE))
    main_meta = loaded["main"][1]
    main, first = loaded["main"][0], loaded["R0"][0]
    # names[label]: the change that produced that revision from the one before it
    steps = [(step, loaded[label][0]) for label, _, step in CHAIN] + [(LATER, main)]

    document: dict[str, Any] = {
        "harness": {key: harness[key] for key in ("git_commit", "git_dirty")},
        "tolerance": TOLERANCE,
        "pdi_f_sha256": records[DOUBLE]["pdi_f_sha256"],
        "soilcnst_sha256": records[DOUBLE]["soilcnst_sha256"],
        "compiler": {name: {k: r[k] for k in ("gfortran", "gfortran_flags")} for name, r in records.items()},
        "executables": {
            "double": digest_double,
            "single": digest_single,
            "double_is_the_refimpl31_executable": digest_double
            == study.contract.read_json(exploratory.RECORDED)["runs"][DOUBLE]["pdi_executable_sha256"],
        },
        "revisions": [
            {
                "label": label,
                "commit": wanted[label],
                "change": step,
                "source_sha256": loaded[label][1]["source_sha256"],
            }
            for label, _, step in CHAIN
        ]
        + [{"label": "main", "commit": commit, "change": LATER, "source_sha256": main_meta["source_sha256"]}],
        "library_main_vs_pdi_f_double_per_process": _stage_table(main, each_double),
        "pdi_f_builds": {
            "single_vs_double_per_process": {
                key: _bounds(each_single[key], each_double[key], divisions) for key in ("z", *INDEXES)
            },
            "single_vs_double_single_process": {
                key: _bounds(single_registered[key], double_registered[key], divisions) for key in ("z", *INDEXES)
            },
            "double_single_process_vs_per_process": {
                key: _bounds(double_registered[key], each_double[key], divisions) for key in ("z", *INDEXES)
            },
            "single_vs_double_per_process_stages": _stage_table(each_single, each_double),
        },
        "recursion_on_own_z": {"double": recursion_on_own_z(each_double), "single": recursion_on_own_z(each_single)},
        "library_main_vs_pdi_f_double_single_process": {
            key: _bounds(main[key], double_registered[key], divisions) for key in ("z", *INDEXES)
        },
        "by_revision": {},
        "stepwise_change_between_revisions": {},
        "library_changed_between_R0_and_main": {},
        "attribution": {},
    }
    worst = divisions.index(document["pdi_f_builds"]["single_vs_double_per_process"]["pdsi"]["worst_division"])
    document["pdi_f_builds"]["worst_pdsi_division_single_vs_double"] = first_visible_difference(
        each_single, each_double, worst
    )
    document["pdi_f_builds"]["worst_pdsi_division_single_vs_double"]["first_spell_state_difference"] = (
        first_spell_state_difference({"single": each_single["z"][worst], "double": each_double["z"][worst]})
    )
    for key in ("z", *INDEXES):
        document["by_revision"][key] = _by_revision(
            {label: stages[key] for label, (stages, _) in loaded.items()}, each_double[key]
        )
        document["stepwise_change_between_revisions"][key] = _stepwise(
            [("R0", "", first[key])]
            + [(label, step, loaded[label][0][key]) for label, _, step in CHAIN[1:]]
            + [("main", LATER, main[key])]
        )
        moved = differing(first[key], main[key])
        document["library_changed_between_R0_and_main"][key] = {
            "months": int(moved.sum()),
            "months_in_last_24": int(moved[:, -END:].sum()),
            "months_before_last_24": int(moved[:, :-END].sum()),
            "max_abs": max_abs(first[key], main[key]),
        }
    for key in INDEXES:
        named = attribute(each_double[key], [(step, stages[key]) for step, stages in steps])
        document["attribution"][key] = {
            "counts": {label: len(months) for label, months in named.items()},
            "months_before_last_24": {
                label: sum(month < study.MONTHS - END for _, month in months) for label, months in named.items()
            },
            "months": {
                label: [[divisions[row], study.START_YEAR + month // 12, month % 12 + 1] for row, month in months]
                for label, months in named.items()
            },
        }
    if study._provenance.snapshot(study.ROOT) != started_at or fixtures_modified():
        raise SystemExit("the checkout or its fixtures changed during the comparison; nothing written")
    results.mkdir(parents=True, exist_ok=True)  # NOSONAR (S8707)
    study.contract.write_json(results / "fidelity.json", study.metrics.jsonable(document))
    return document


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("library", "compare"))
    parser.add_argument("out", nargs="?", type=study.contract.path_arg, help="library: the .npz to write")
    parser.add_argument("--revision", help="library: the commit whose src is imported")
    parser.add_argument("--stages", action="store_true")
    parser.add_argument("--work", type=study.contract.path_arg)
    parser.add_argument("--results", type=study.contract.path_arg, default=RESULTS)
    parser.add_argument("--allow-dirty", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.command == "library":
        if arguments.out is None or arguments.revision is None:
            parser.error("library needs OUT.npz and --revision")
        run_library(arguments.out, arguments.revision, arguments.stages)
    else:
        if arguments.work is None:
            parser.error("compare needs --work")
        compare(arguments.work, arguments.results, arguments.allow_dirty)


if __name__ == "__main__":
    main()
