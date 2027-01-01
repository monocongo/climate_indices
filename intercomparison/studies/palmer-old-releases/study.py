"""Issue 2047: the standard Palmer indices of releases 1.0.13, 2.4.0 and 3.2.0 against release 3.4.1.

The design, the measures and the expectations are in
``docs/research/reference-papers/palmer-old-releases-prereg.md``.

usage, from a clean checkout:
    uv run python intercomparison/studies/palmer-old-releases/study.py run {1.0.13,2.4.0,3.2.0,3.4.1}
    uv run python intercomparison/studies/palmer-old-releases/study.py score

``run`` builds the release's environment from its lock file under ``work/`` and calls ``worker.py`` in it.
It refuses an earlier release unless the annotated tag ``prereg/2047-1`` is an ancestor of HEAD and the
tree is clean. ``--jobs`` sets the number of processes (4 by default). ``score`` reads the runs and writes ``results/results.json``.

``--amendment-1`` before the command applies amendment 1 of the pre-registration: release 1.0.13 on Python 3.9.
Its runs are in ``work/amendment-1/`` and its scores in ``results/results-amendment-1.json``, so the
registered ones stay as they are.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess  # nosec B404 # runs uv and the environment's Python, without a shell
import sys
from collections.abc import Iterator, Mapping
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
AMENDMENT_1 = {**PYTHON, "1.0.13": "3.9"}  # indices.scpdsi() of 1.0.13 does not compile on 3.10
AMENDMENT_1_RECORD = {
    "number": 1,
    "date": "2027-01-01",
    "reason": "indices.scpdsi() of 1.0.13 failed in all 344 divisions on Python 3.10; release 1.0.13 runs on Python 3.9",
    "post_hoc": True,
}
FIXTURES = ROOT / "tests/fixture/palmer"
AWC = ROOT / "tests/fixture/palmer_awc.json"
INDEXES = worker.INDEXES
WORKER = HERE / "worker.py"
PROVENANCE_FILE = "provenance.json"
FULL, MAIN = 1536, 1524
EXPECTED_LENGTH = {"R1": MAIN, "Ref-2021": MAIN}  # every other run returns the full record
DROUGHT_EDGES = (-4.0, -3.0, -2.0, -1.0, -0.5)
WET_EDGES = (0.5, 1.0, 2.0, 3.0, 4.0)
EQUAL = 0.005  # half of the last digit of a two-decimal value, the reporting precision of protocol.md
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


def archive_digest(lock: Path) -> str:
    """Read the SHA-256 of the one climate-indices archive that a lock file allows.

    Args:
        lock: The lock file of a release.

    Returns:
        The digest. ``uv pip sync --require-hashes`` installs no other archive.

    Raises:
        SystemExit: If the lock allows more than one archive.
    """
    entry = re.search(
        r"^climate-indices==\S+ \\\n((?: {4}--hash=.*\n)+)", lock.read_text(encoding="utf-8"), re.MULTILINE
    )
    digests = re.findall(r"sha256:([0-9a-f]{64})", entry[1]) if entry else []
    if len(digests) != 1:
        raise SystemExit(f"{lock.name} must allow exactly one climate-indices archive, not {len(digests)}")
    return digests[0]


def guard(release: str, repo: Path = ROOT) -> dict[str, str] | None:
    """Refuse an earlier release before the tag exists or from a modified tree.

    Args:
        release: The release to run.
        repo: The checkout.

    Returns:
        The tag and its commit, or None for the reference release.

    Raises:
        SystemExit: If the annotated tag is not an ancestor of HEAD, the tree is modified, or HEAD moves
            during the check.
    """
    if release == REFERENCE:
        return None
    before = _provenance.snapshot(repo)
    tag = _provenance.preregistration(repo, TAG)
    if before.endswith("+dirty"):
        raise SystemExit("the tree is modified; an earlier release runs from a clean checkout only")
    if _provenance.snapshot(repo) != before:
        raise SystemExit("the checkout changed during the tag check")
    return tag


@contextlib.contextmanager
def exclusive(work: Path) -> Iterator[None]:
    """Hold the work directory, so that two commands cannot mix their files.

    Args:
        work: The work directory; it is created if needed.

    Raises:
        SystemExit: If another command holds it.
    """
    work.mkdir(parents=True, exist_ok=True)
    with (work / "lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another study.py is using {work}") from None
        yield


def run(release: str, work: Path, jobs: int, versions: Mapping[str, str] = PYTHON) -> None:
    """Build the release's environment from its lock, then make every run of that release.

    The results of an earlier attempt are removed first. A command that fails is recorded in
    ``failures/<release>.json``, which ``score`` reports.

    Args:
        release: A key of ``PYTHON``.
        work: The work directory.
        jobs: The number of worker processes.
        versions: The Python version of each release.

    Raises:
        SystemExit: If the guard refuses the release, a command fails, or the checkout changes.
    """
    started = _provenance.snapshot(ROOT)
    tag = guard(release)
    names = [name for name, spec in worker.RUNS.items() if spec[0] == release]
    failure = work / "failures" / f"{release}.json"
    for name in names:
        shutil.rmtree(work / name, ignore_errors=True)
    failure.unlink(missing_ok=True)
    lock = HERE / "locks" / f"{release}.txt"
    archive = archive_digest(lock)
    environment = work / "environments" / release
    python = environment / "bin" / "python"
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV", "UV_PROJECT"))}
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("uv is not installed")

    def call(command: list[str], log: Path) -> None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as handle:
            status = subprocess.run(  # nosec B603 # fixed arguments, no shell
                command, check=False, env=clean, cwd=work, stdout=handle, stderr=subprocess.STDOUT
            ).returncode
        if status:
            failure.parent.mkdir(exist_ok=True)
            output = log.read_text(encoding="utf-8", errors="replace")[-4000:]
            record = {"command": command, "status": status, "output": output, "platform": platform.platform()}
            worker.write_json(failure, {**record, "repository": started})
            raise SystemExit(f"{' '.join(command)}\nended with status {status}:\n{output}")

    call(
        [uv, "venv", "--no-project", "--clear", "--python", versions[release], str(environment)],
        work / "environments" / f"{release}-venv.log",
    )
    call(
        [uv, "pip", "sync", "--require-hashes", "--only-binary", ":all:", "--python", str(python), str(lock)],
        work / "environments" / f"{release}-sync.log",
    )
    divisions, precips, pet, awc = load_inputs()
    consumed = input_checksums(divisions)
    np.savez(work / "inputs.npz", divisions=np.array(divisions), precips=precips, pet=pet, awc=awc)
    for name in names:
        out = work / name
        # -I keeps the directory of worker.py, which is in the checkout, out of the import path
        call([str(python), "-I", str(WORKER), name, "--jobs", str(jobs)], out / "run.log")
        measured = json.loads((out / "worker.json").read_text(encoding="utf-8"))
        if _provenance.snapshot(ROOT) != started:
            raise SystemExit("the checkout changed during the run")
        record = {
            **measured,
            "repository": started,
            "preregistration": tag,
            "archive_sha256": archive,
            "lock_sha256": _sha256(lock),
            "worker_sha256": _sha256(WORKER),
            "inputs": consumed,
            "calibration_years": [worker.CAL_FIRST, worker.CAL_LAST],
            "series_sha256": _sha256(out / worker.SERIES_FILE),
        }
        worker.write_json(out / PROVENANCE_FILE, record)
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
    """Compute the registered measures of one index over one window.

    Args:
        index: A name of ``INDEXES``; it decides which measures apply.
        earlier: The earlier release's values, (division, month).
        reference: The reference values, of the same shape.
        divisions: The division of each row.

    Returns:
        The measures by name. A month counts only where both values are finite.
    """
    finite = np.isfinite(earlier) & np.isfinite(reference)
    d = np.where(finite, earlier - np.where(finite, reference, 0.0), 0.0)
    d = np.where(finite, d, 0.0)
    result: dict[str, Any] = {
        "months_compared": int(finite.sum()),
        "months_finite_in_one_only": int((np.isfinite(earlier) != np.isfinite(reference)).sum()),
        "months_finite_in_neither": int((~np.isfinite(earlier) & ~np.isfinite(reference)).sum()),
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
        i, month = np.unravel_index(int(np.where(finite, np.abs(d), -1.0).argmax()), d.shape)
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
    """Whether lag 0 has the smallest median |difference| of the lags -12 to 12 in every completed division.

    ``aligned`` is None when no division completed, because there is nothing to check.
    """
    n = earlier_z.shape[1]
    core = np.arange(12, n - 12)
    completed = np.isfinite(earlier_z).any(axis=1)
    lags = [lag for lag in range(-12, 13) if lag != 0]

    def distance(lag: int) -> np.ndarray:
        gap = np.abs(earlier_z[completed][:, core] - reference_z[completed][:, core + lag])
        return np.asarray(np.nanmedian(gap, axis=1))

    if not completed.any():
        return {"aligned": None, "divisions": 0, "failed": 0}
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
    """Judge each registered expectation.

    Args:
        runs: The series of each run that is present.
        pairs: The comparisons that ``score`` made, by label.
        pet: The PET of each division, (division, month).

    Returns:
        True or False by expectation, or None where a value that the verdict needs is absent or not finite.
    """
    verdicts: dict[str, Any] = dict.fromkeys(("E1", "E2", "E3", "E4", "E5", "E6"))
    standard = ("pdsi", "phdi", "pmdi")

    def finite(names: tuple[str, ...], indexes: tuple[str, ...], months: int) -> bool:
        return all(n in runs and np.isfinite(runs[n][i][:, :months]).all() for n in names for i in indexes)

    def equal(a: np.ndarray, b: np.ndarray) -> bool:
        return not exceeds(a - b, EQUAL).any()

    if finite(("R2", "R3", "Ref"), ("zindex",), FULL):
        verdicts["E1"] = all(equal(runs[n]["zindex"], runs["Ref"]["zindex"]) for n in ("R2", "R3"))
    if finite(("R2", "R3"), INDEXES, FULL):
        verdicts["E2"] = all(equal(runs["R2"][i], runs["R3"][i]) for i in INDEXES)
    if finite(("R3", "Ref"), standard, FULL):
        full = pairs["3.2.0, full record"]
        counts = {i: full[i]["over_0.005"]["months"] for i in standard}
        verdicts["E3"] = counts == {"pdsi": 177, "phdi": 24, "pmdi": 856}
    if finite(("R1", "Ref"), ("zindex",), MAIN):
        d = runs["R1"]["zindex"][:, :MAIN] - runs["Ref"]["zindex"][:, :MAIN]
        known = loss_coefficient_months(pet)[:, :MAIN]
        over = exceeds(d, EQUAL)
        verdicts["E4"] = bool(over.sum() == 73 and not over[~known].any() and (d[known] > 0).all())
    if finite(("R1", "Ref"), ("pdsi",), MAIN):
        over_05 = pairs["1.0.13, main window"]["pdsi"]["over_0.05"]
        half = len(pet) / 2
        verdicts["E5"] = bool(over_05["divisions"] > half and over_05["share_per_division"]["median"] < 0.05)
    if finite(("U-mm", "R2", "R3", "Ref"), ("pdsi",), FULL) and finite(("R1", "Ref-2021"), ("pdsi",), MAIN):
        unit = pairs["unit error, against 3.4.1"]["pdsi"]
        largest = max(pairs[label]["pdsi"]["mae"]["median"] for label in INCH_PAIRS)
        changed = 1 - unit["same_category"]["share_per_division"]["median"]
        verdicts["E6"] = bool(changed > 0.25 and unit["mae"]["median"] > largest)
    return verdicts


def score(runs: Mapping[str, Series], divisions: list[str], pet: np.ndarray) -> dict[str, Any]:
    """Make every registered comparison of the runs that are present, after the alignment check.

    Args:
        runs: The series of each run that is present; both reference runs are needed.
        divisions: The division of each row.
        pet: The PET of each division, (division, month).

    Returns:
        The runs that were not given, the alignment, the comparisons and the verdicts.

    Raises:
        SystemExit: If 1.0.13 is not aligned with the reference.
    """
    result: dict[str, Any] = {"not_run": sorted(set(worker.RUNS) - set(runs)), "pairs": {}}
    if "R1" in runs:
        result["alignment"] = alignment(runs["R1"]["zindex"][:, :MAIN], runs["Ref"]["zindex"][:, :MAIN])
        if result["alignment"]["aligned"] is False:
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


def check_provenance(name: str, record: Mapping[str, Any], inputs: Mapping[str, str], tag: object) -> None:
    """Stop if a run is not the one its directory names, or did not use this checkout's inputs, lock, worker and tag.

    The commits may differ: the protocol allows a run from any descendant of the tag.

    Args:
        name: The run.
        record: Its ``provenance.json``.
        inputs: The checksums of this checkout's input files.
        tag: This checkout's pre-registration tag and commit.

    Raises:
        SystemExit: If one of them differs.
    """
    release, module, function, factor, months = worker.RUNS[name]
    expected = {
        "run": name,
        "function": f"{module}.{function}",
        "factor_on_precipitation_and_pet": factor,
        "months_of_input": months,
        "inputs": inputs,
        "lock_sha256": _sha256(HERE / "locks" / f"{release}.txt"),
        "worker_sha256": _sha256(WORKER),
    }
    if release != REFERENCE:
        expected["preregistration"] = tag
    for field, value in expected.items():
        if record.get(field) != value:
            raise SystemExit(f"{name}: {field} is not that of this checkout; run release {release} again")


def load_runs(
    work: Path, divisions: list[str], tag: object = None
) -> tuple[dict[str, Series], dict[str, Any], dict[str, list[int]]]:
    """Load each run that is present, except every run of an earlier release with an unexpected length.

    Args:
        work: The work directory.
        divisions: The divisions that every run must hold, in order.
        tag: This checkout's pre-registration tag and commit.

    Returns:
        The series and the provenance, by run, and the lengths of each run that has an unexpected one.

    Raises:
        SystemExit: If a file changed after the run, the provenance differs, or a reference run has an
            unexpected length.
    """
    runs: dict[str, Series] = {}
    provenance: dict[str, Any] = {}
    unexpected: dict[str, list[int]] = {}
    inputs = input_checksums(divisions)
    for name in worker.RUNS:
        record = work / name / PROVENANCE_FILE
        if not record.exists():
            continue
        provenance[name] = json.loads(record.read_text(encoding="utf-8"))
        check_provenance(name, provenance[name], inputs, tag)
        if _sha256(work / name / worker.SERIES_FILE) != provenance[name]["series_sha256"]:
            raise SystemExit(f"{name}: series.npz is not the file that the run wrote")
        wanted = [EXPECTED_LENGTH.get(name, FULL)]
        if provenance[name]["output_lengths"] not in (wanted, []):
            if worker.RUNS[name][0] == REFERENCE:
                raise SystemExit(f"{name}: returned {provenance[name]['output_lengths']} months, expected {wanted}")
            unexpected[name] = provenance[name]["output_lengths"]
            continue
        with np.load(work / name / worker.SERIES_FILE) as data:
            if data["divisions"].tolist() != divisions:
                raise SystemExit(f"{name}: the divisions differ from the fixtures")
            runs[name] = {i: data[i] for i in INDEXES}
    stopped = {worker.RUNS[name][0] for name in unexpected}
    return {n: r for n, r in runs.items() if worker.RUNS[n][0] not in stopped}, provenance, unexpected


def check_reference(runs: Mapping[str, Series], divisions: list[str]) -> float:
    """Stop if a reference run is absent or incomplete, or differs from the committed outputs.

    Args:
        runs: The series of each run that is present.
        divisions: The division of each row.

    Returns:
        The largest absolute difference of release 3.4.1 from the committed outputs.

    Raises:
        SystemExit: If a reference value is missing or the difference is above the tolerance.
    """
    for name, months in (("Ref", FULL), ("Ref-2021", MAIN)):
        if name not in runs:
            raise SystemExit(f"run release {REFERENCE} first: {name} is absent")
        for index in INDEXES:
            if not np.isfinite(runs[name][index][:, :months]).all():
                raise SystemExit(f"{REFERENCE} failed: {name} has missing {index} values")
    largest = 0.0
    for index in INDEXES:
        stored = np.stack([np.load(FIXTURES / d / f"{index}.npy") for d in divisions])
        largest = max(largest, float(np.abs(runs["Ref"][index] - stored).max()))
    if not metrics.within_tolerance(largest, EQUAL):
        raise SystemExit(f"{REFERENCE} differs from the committed outputs by {largest}")
    return largest


def check_python(provenance: Mapping[str, Any], versions: Mapping[str, str]) -> None:
    """Stop when a run is from another Python version than the one chosen for its release.

    Args:
        provenance: The provenance, by run.
        versions: The Python version of each release.

    Raises:
        SystemExit: If a version differs.
    """
    for name, record in provenance.items():
        wanted = versions[worker.RUNS[name][0]]
        if not record["python"].startswith(f"{wanted}."):
            raise SystemExit(f"{name}: ran on Python {record['python']}, expected {wanted}")


def write_results(
    work: Path,
    filename: str = "results.json",
    versions: Mapping[str, str] = PYTHON,
    amendment: Mapping[str, Any] | None = None,
) -> None:
    """Score the runs in the work directory and write the scores under ``results/``.

    Args:
        work: The work directory.
        filename: The name of the file.
        versions: The Python version that each release must have run on.
        amendment: The amendment that the scores belong to; None for the registered scores.

    Raises:
        SystemExit: If a run is from another Python version.
    """
    divisions, _, pet, _ = load_inputs()
    earlier = any((work / name / PROVENANCE_FILE).exists() for name in ("R1", "R2", "R3", "U-mm", "U-in"))
    tag = _provenance.preregistration(ROOT, TAG if earlier else None)
    runs, provenance, unexpected = load_runs(work, divisions, tag)
    check_python(provenance, versions)
    failures = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((work / "failures").glob("*.json"))}
    document = {
        "protocol": "1.1.0",
        **({"amendment": amendment} if amendment else {}),
        "preregistration": tag,
        "repository": _provenance.snapshot(ROOT),
        "seed": SEED,
        "reference_against_committed_outputs": check_reference(runs, divisions),
        **score(runs, divisions, pet),
        "not_run": sorted(set(worker.RUNS) - set(provenance)),
        # the protocol stops the scoring of a release with an unexpected length until an amendment explains it
        "unexpected_lengths": unexpected,
        "failures": failures,
        "inputs": input_checksums(divisions),
        # the inputs are the same for every run, which load_runs checked
        "runs": {name: {k: v for k, v in record.items() if k != "inputs"} for name, record in provenance.items()},
    }
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    worker.write_json(out / filename, metrics.jsonable(document))


def main() -> None:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, default=HERE / "work")
    parser.add_argument("--amendment-1", action="store_true", help="release 1.0.13 on Python 3.9, post hoc")
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("release", choices=sorted(PYTHON))
    run_parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    commands.add_parser("score")
    arguments = parser.parse_args()
    work, versions, filename, amendment = arguments.work.resolve(), PYTHON, "results.json", None
    if arguments.amendment_1:
        work, versions, filename = work / "amendment-1", AMENDMENT_1, "results-amendment-1.json"
        amendment = AMENDMENT_1_RECORD
    with exclusive(work):
        if arguments.command == "run":
            run(arguments.release, work, arguments.jobs, versions)
        else:
            write_results(work, filename, versions, amendment)


if __name__ == "__main__":
    main()
