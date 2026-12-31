"""Issue 2047: the standard Palmer indices of releases 1.0.13, 2.4.0 and 3.2.0 against release 3.4.1.

The design, the measures and the expectations are in
``docs/research/reference-papers/palmer-old-releases-prereg.md``.

usage, from a clean checkout:
    uv run python intercomparison/studies/palmer-old-releases/study.py run {1.0.13,2.4.0,3.2.0,3.4.1}
    uv run python intercomparison/studies/palmer-old-releases/study.py score

``run`` builds the release's environment from its lock file under ``work/`` and calls ``worker.py`` in it.
It refuses an earlier release unless the annotated tag ``prereg/2047-1`` is an ancestor of HEAD and the
tree is clean. ``score`` reads the runs and writes ``results/results.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess  # nosec B404 # runs uv and the environment's Python, without a shell
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "intercomparison"))
sys.path.insert(0, str(ROOT / "docs/research/reference-papers/containers"))
sys.path.insert(0, str(HERE))
import _provenance  # noqa: E402
import metrics  # noqa: E402
import worker  # noqa: E402

TAG = "prereg/2047-1"
SEED = 2047
REFERENCE = "3.4.1"
PYTHON = {"1.0.13": "3.10", "2.4.0": "3.12", "3.2.0": "3.12", REFERENCE: "3.12"}
FIXTURES = ROOT / "tests/fixture/palmer"
AWC = ROOT / "tests/fixture/palmer_awc.json"
INDEXES = worker.INDEXES
FULL, MAIN = 1536, 1524
EXPECTED_LENGTH = {"R1": MAIN, "Ref-2021": MAIN}  # every other run returns the full record
DROUGHT_EDGES = (-4.0, -3.0, -2.0, -1.0, -0.5)
WET_EDGES = (0.5, 1.0, 2.0, 3.0, 4.0)
EQUAL = 1e-6
FIXTURE_TOLERANCE = 5e-5
# label -> (earlier run, reference run, months compared)
PAIRS = {
    "1.0.13, main window": ("R1", "Ref", MAIN),
    "2.4.0, main window": ("R2", "Ref", MAIN),
    "3.2.0, main window": ("R3", "Ref", MAIN),
    "1.0.13, reference cut after 2021": ("R1", "Ref-2021", MAIN),
    "2.4.0, full record": ("R2", "Ref", FULL),
    "3.2.0, full record": ("R3", "Ref", FULL),
    "unit error, against 3.4.1": ("U-mm", "Ref", FULL),
    "unit error, against the same function in inches": ("U-mm", "U-in", FULL),
}
INCH_PAIRS = tuple(label for label in PAIRS if not label.startswith("unit error"))

Series = dict[str, np.ndarray]  # index name -> (division, month)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """The divisions in name order with their precipitation, PET and capacity, in inches."""
    awc = json.loads(AWC.read_text())
    divisions = sorted(p.name for p in FIXTURES.iterdir() if p.is_dir())
    precips, pet = (np.stack([np.load(FIXTURES / d / f"{n}.npy") for d in divisions]) for n in ("precips", "pet"))
    return divisions, precips, pet, np.array([float(awc[d]) for d in divisions])


def input_checksums(divisions: list[str]) -> dict[str, str]:
    """The SHA-256 of every input file, by its path in the repository."""
    paths = [AWC, *(FIXTURES / d / f"{n}.npy" for d in divisions for n in ("precips", "pet"))]
    return {p.relative_to(ROOT).as_posix(): _sha256(p) for p in paths}


def guard(release: str, repo: Path = ROOT) -> dict[str, str] | None:
    """Refuse an earlier release before the tag exists or from a modified tree; return the tag."""
    if release == REFERENCE:
        return None
    tag = _provenance.preregistration(repo, TAG)
    if _provenance.snapshot(repo).endswith("+dirty"):
        raise SystemExit("the tree is modified; an earlier release runs from a clean checkout only")
    return tag


def run(release: str, work: Path) -> None:
    """Build the release's environment from its lock, then make every run of that release."""
    tag = guard(release)
    started = _provenance.snapshot(ROOT)
    lock = HERE / "locks" / f"{release}.txt"
    environment = work / "environments" / release
    python = environment / "bin" / "python"
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV", "UV_PROJECT"))}
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("uv is not installed")
    work.mkdir(parents=True, exist_ok=True)
    for command in (
        [uv, "venv", "--no-project", "--clear", "--python", PYTHON[release], str(environment)],
        [uv, "pip", "sync", "--require-hashes", "--only-binary", ":all:", "--python", str(python), str(lock)],
    ):
        subprocess.run(command, check=True, env=clean, cwd=work)  # nosec B603 # fixed arguments, no shell
    divisions, precips, pet, awc = load_inputs()
    inputs = work / "inputs.npz"
    np.savez(inputs, divisions=np.array(divisions), precips=precips, pet=pet, awc=awc)
    for name in (n for n, spec in worker.RUNS.items() if spec[0] == release):
        out = work / name
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir()
        with (out / "run.log").open("w") as log:
            subprocess.run(  # nosec B603 # fixed arguments, no shell
                [str(python), str(HERE / "worker.py"), release, name, str(inputs), str(out)],
                check=True, env=clean, cwd=work, stdout=log, stderr=subprocess.STDOUT,
            )  # fmt: skip
        measured = json.loads((out / "worker.json").read_text())
        if _provenance.snapshot(ROOT) != started:
            raise SystemExit("the checkout changed during the run")
        record = {
            **measured,
            "repository": started,
            "preregistration": tag,
            "lock_sha256": _sha256(lock),
            "calibration_years": [worker.CAL_FIRST, worker.CAL_LAST],
            "series_sha256": _sha256(out / "series.npz"),
        }
        (out / "provenance.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        print(f"{name}: {len(divisions) - len(measured['errors'])} of {len(divisions)} divisions")


def classify(values: np.ndarray) -> np.ndarray:
    """Palmer's class, -5 to 5; a value on an edge is in the class farther from zero."""
    dry = sum((values <= edge).astype(int) for edge in DROUGHT_EDGES)
    wet = sum((values >= edge).astype(int) for edge in WET_EDGES)
    return np.asarray(wet - dry)


def exceeds(difference: np.ndarray, limit: float) -> np.ndarray:
    """Whether each absolute difference is above the limit, by the protocol's tolerance rule."""
    return np.abs(difference) > limit * (1 + 1e-9)


def _per_division(hits: np.ndarray, finite: np.ndarray) -> np.ndarray:
    """The share of each division's finite months that are hits; NaN without any."""
    counts = finite.sum(axis=1)
    return np.where(counts > 0, (hits & finite).sum(axis=1) / np.maximum(counts, 1), np.nan)


def _summary(values: np.ndarray, row: int) -> dict[str, Any]:
    low, high = metrics.median_interval(values, seed=SEED, row=row)
    return {**metrics.across_unit_summary(values), "median_interval_95": [low, high]}


def compare(index: str, earlier: np.ndarray, reference: np.ndarray, divisions: list[str]) -> dict[str, Any]:
    """The registered measures of one index over one window; both arrays are (division, month)."""
    finite = np.isfinite(earlier) & np.isfinite(reference)
    d = np.where(finite, earlier - np.where(finite, reference, 0.0), 0.0)
    d = np.where(finite, d, 0.0)
    result: dict[str, Any] = {
        "months_compared": int(finite.sum()),
        "months_finite_in_one_only": int((np.isfinite(earlier) != np.isfinite(reference)).sum()),
    }
    for limit in (EQUAL, 0.05, 1.0):
        over = exceeds(d, limit)
        result[f"over_{limit:g}"] = {
            "months": int(over.sum()),
            "share": float(over.sum() / finite.sum()) if finite.any() else None,
            "divisions": int(over.any(axis=1).sum()),
            "share_per_division": _summary(_per_division(over, finite), row=6),
        }
    if finite.any():
        i, month = np.unravel_index(int(np.abs(d).argmax()), d.shape)
        year = worker.START_YEAR + int(month) // 12
        result["largest"] = {
            "absolute_difference": float(abs(d[i, month])),
            "division": divisions[i],
            "month": f"{year}-{int(month) % 12 + 1:02d}",
        }
    counts = finite.sum(axis=1)
    result["mae"] = _summary(np.where(counts > 0, np.abs(d).sum(axis=1) / np.maximum(counts, 1), np.nan), row=4)
    if index == "zindex":
        result["same_category"] = "not applicable"
        return result
    same = (classify(earlier) == classify(reference)) & finite
    result["same_category"] = {
        "share": float(same.sum() / finite.sum()) if finite.any() else None,
        "share_per_division": _summary(_per_division(same, finite), row=7),
    }
    if index == "pdsi":
        result["at_or_below_minus_2"] = {
            "enter": int((finite & (earlier <= -2) & (reference > -2)).sum()),
            "leave": int((finite & (earlier > -2) & (reference <= -2)).sum()),
        }
    return result


def alignment(earlier_z: np.ndarray, reference_z: np.ndarray) -> dict[str, Any]:
    """Whether lag 0 has the smallest median |difference| of the lags -12 to 12 in every completed division."""
    n = earlier_z.shape[1]
    core = np.arange(12, n - 12)
    completed = np.isfinite(earlier_z).any(axis=1)
    lags = [lag for lag in range(-12, 13) if lag != 0]

    def distance(lag: int) -> np.ndarray:
        gap = np.abs(earlier_z[completed][:, core] - reference_z[completed][:, core + lag])
        return np.asarray(np.nanmedian(gap, axis=1))

    if not completed.any():
        return {"aligned": False, "divisions": 0, "failed": 0}
    zero = distance(0)
    failed = ~(zero < np.min([distance(lag) for lag in lags], axis=0))
    return {"aligned": not failed.any(), "divisions": int(completed.sum()), "failed": int(failed.sum())}


def loss_coefficient_months(pet: np.ndarray) -> np.ndarray:
    """E4: months with PET above zero in a calendar month whose PET is zero in the whole calibration period."""
    years = pet.reshape(pet.shape[0], -1, 12)
    first, last = worker.CAL_FIRST - worker.START_YEAR, worker.CAL_LAST - worker.START_YEAR
    never = (years[:, first : last + 1] == 0).all(axis=1, keepdims=True)
    return np.asarray((never & (years > 0)).reshape(pet.shape))


def expectations(runs: Mapping[str, Series], pairs: Mapping[str, Any], pet: np.ndarray) -> dict[str, Any]:
    """The verdict on each registered expectation; None where a run is absent or incomplete."""
    verdicts: dict[str, Any] = dict.fromkeys(("E1", "E2", "E3", "E4", "E5", "E6"))

    def complete(*names: str) -> bool:
        return all(n in runs and np.isfinite(np.stack(list(runs[n].values()))[..., :MAIN]).all() for n in names)

    def equal(a: np.ndarray, b: np.ndarray) -> bool:
        return bool(np.isfinite(a - b).all() and not exceeds(a - b, EQUAL).any())

    if complete("R2", "R3"):
        verdicts["E1"] = all(equal(runs[n]["zindex"], runs["Ref"]["zindex"]) for n in ("R2", "R3"))
        verdicts["E2"] = all(equal(runs["R2"][i], runs["R3"][i]) for i in INDEXES)
    if complete("R3"):
        full = pairs["3.2.0, full record"]
        counts = {i: full[i]["over_1e-06"]["months"] for i in ("pdsi", "phdi", "pmdi")}
        verdicts["E3"] = counts == {"pdsi": 177, "phdi": 24, "pmdi": 858}
    if complete("R1"):
        d = runs["R1"]["zindex"][:, :MAIN] - runs["Ref"]["zindex"][:, :MAIN]
        over, known = exceeds(d, EQUAL), loss_coefficient_months(pet)[:, :MAIN]
        verdicts["E4"] = bool(not (over & ~known).any() and (d[over] > 0).all())
        over_05 = pairs["1.0.13, main window"]["pdsi"]["over_0.05"]
        half = len(pet) / 2
        verdicts["E5"] = bool(over_05["divisions"] > half and over_05["share_per_division"]["median"] < 0.05)
    if complete("U-mm", "R1", "R2", "R3"):
        unit = pairs["unit error, against 3.4.1"]["pdsi"]
        largest = max(pairs[label]["pdsi"]["mae"]["median"] for label in INCH_PAIRS)
        changed = 1 - unit["same_category"]["share_per_division"]["median"]
        verdicts["E6"] = bool(changed > 0.25 and unit["mae"]["median"] > largest)
    return verdicts


def score(runs: Mapping[str, Series], divisions: list[str], pet: np.ndarray) -> dict[str, Any]:
    """Every registered comparison of the runs that are present, after the alignment check."""
    result: dict[str, Any] = {"not_run": sorted(set(worker.RUNS) - set(runs)), "pairs": {}}
    if "R1" in runs:
        result["alignment"] = alignment(runs["R1"]["zindex"][:, :MAIN], runs["Ref"]["zindex"][:, :MAIN])
        if not result["alignment"]["aligned"]:
            raise SystemExit(f"1.0.13 is not aligned with {REFERENCE}: {result['alignment']}")
    for label, (earlier, reference, months) in PAIRS.items():
        if earlier in runs and reference in runs:
            result["pairs"][label] = {
                i: compare(i, runs[earlier][i][:, :months], runs[reference][i][:, :months], divisions) for i in INDEXES
            }
    if "U-mm" in runs and "U-in" in runs:
        mm, inch = runs["U-mm"]["zindex"], runs["U-in"]["zindex"]
        finite = np.isfinite(mm) & np.isfinite(inch)
        if finite.any():
            result["unit_error_opposite_z_sign_share"] = float((mm * inch < 0)[finite].mean())
    result["expectations"] = expectations(runs, result["pairs"], pet)
    return result


def load_runs(work: Path, divisions: list[str]) -> tuple[dict[str, Series], dict[str, Any]]:
    """The series and provenance of each run present; stop at an unexpected length or a changed file."""
    runs: dict[str, Series] = {}
    provenance: dict[str, Any] = {}
    for name in worker.RUNS:
        record = work / name / "provenance.json"
        if not record.exists():
            continue
        provenance[name] = json.loads(record.read_text())
        if _sha256(work / name / "series.npz") != provenance[name]["series_sha256"]:
            raise SystemExit(f"{name}: series.npz is not the file that the run wrote")
        wanted = [EXPECTED_LENGTH.get(name, FULL)]
        if provenance[name]["output_lengths"] not in (wanted, []):
            raise SystemExit(f"{name}: returned {provenance[name]['output_lengths']} months, expected {wanted}")
        with np.load(work / name / "series.npz") as data:
            if data["divisions"].tolist() != divisions:
                raise SystemExit(f"{name}: the divisions differ from the fixtures")
            runs[name] = {i: data[i] for i in INDEXES}
    return runs, provenance


def check_reference(reference: Series, divisions: list[str]) -> float:
    """The largest difference of release 3.4.1 from the committed outputs; stop above the tolerance."""
    largest = 0.0
    for index in INDEXES:
        stored = np.stack([np.load(FIXTURES / d / f"{index}.npy") for d in divisions])
        largest = max(largest, float(np.abs(reference[index] - stored).max()))
    if not metrics.within_tolerance(largest, FIXTURE_TOLERANCE):
        raise SystemExit(f"{REFERENCE} differs from the committed outputs by {largest}")
    return largest


def main() -> None:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, default=HERE / "work")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run").add_argument("release", choices=sorted(PYTHON))
    commands.add_parser("score")
    arguments = parser.parse_args()
    work = arguments.work.resolve()
    if arguments.command == "run":
        run(arguments.release, work)
        return
    divisions, _, pet, _ = load_inputs()
    runs, provenance = load_runs(work, divisions)
    if not {"Ref", "Ref-2021"} <= runs.keys():
        raise SystemExit(f"run release {REFERENCE} first")
    document = {
        "protocol": "1.1.0",
        "preregistration": _provenance.preregistration(ROOT, TAG),
        "repository": _provenance.snapshot(ROOT),
        "seed": SEED,
        "reference_against_committed_outputs": check_reference(runs["Ref"], divisions),
        **score(runs, divisions, pet),
        "runs": provenance,
        "inputs": input_checksums(divisions),
    }
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(metrics.jsonable(document), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
