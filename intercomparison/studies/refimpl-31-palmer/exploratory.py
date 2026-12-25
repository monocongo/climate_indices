"""REFIMPL-31 (issue 1633): exploratory analyses made after the verdicts were read (Amendment 5, post hoc).

They change no registered verdict.

usage:
    exploratory.py summary RESULTS_DIR
        per pair and index: across-division medians and maxima from metrics.json and attribution.json;
        writes RESULTS_DIR/exploratory.json
    exploratory.py pdi-per-process [RESULTS_DIR] --work DIR
        runs the recorded double-precision pdi.f executable once per division, each in a fresh process,
        and compares it with the library's pdsi() and with the registered single-process run;
        stops before running anything unless the inputs, the executable, the soil file and the runs it
        reads match RESULTS_DIR/inputs.json, which `study.py compare` writes;
        writes RESULTS_DIR/exploratory-pdi-per-process.json (RESULTS_DIR defaults to DIR/results)
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import subprocess  # nosec B404 # runs the recorded pdi.f executable and prep.py, with literal arguments and no shell
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study  # noqa: E402
import verdicts  # noqa: E402

TOLERANCE = 1e-6  # "equivalent" in the protocol: a difference above it is a difference
END = 24  # months at the end of the record, where a spell can still be pending
PRE = study.ROOT / "docs/research/reference-papers/containers/palmer-ncei-pdi"
RECORDED = Path(__file__).resolve().parent / "results" / "inputs.json"  # the committed manifest of the registered run
DOUBLE, SINGLE = "pdi_f-supplied-dp", "pdi_f-supplied-sp"
SOIL_HEADER_ROWS = 58  # rows of soilcnst.asc that run.sh drops (`tail -n +59`) to leave the 344 divisions
FORT14 = "fort.14"  # the soil file pdi.f reads from its working directory


def _median(values: list[float | None]) -> float | None:
    finite = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(finite)) if finite else None


def summary(results: Path) -> dict[str, Any]:
    document = verdicts.load_metrics(results)
    collected: dict[tuple[str, str], dict[str, list[float | None]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    wanted = {4: ("mae",), 5: ("d",), 6: ("share",), 7: ("same_class", "within_one")}
    for record in document["records"]:
        stage = record["options"].get("stage")
        if record["unit"] is None or record["row"] not in wanted or stage not in study.INDEXES:
            continue
        for key in wanted[record["row"]]:
            collected[record["options"]["pair"], stage][key].append(record["values"][key])
    pairs: dict[str, Any] = {}
    for (pair, stage), keys in sorted(collected.items()):
        entry = {f"median_{k}": _median(v) for k, v in keys.items()}
        finite = [d for d in keys["d"] if d is not None]
        pairs.setdefault(pair, {})[stage] = {
            **entry,
            "max_d": max(finite) if finite else None,
            "divisions": len(keys["d"]),
        }
    _add_class_counts(pairs, results)
    return pairs


def _add_class_counts(pairs: dict[str, Any], results: Path) -> None:
    attribution = json.loads((results / "attribution.json").read_text())
    for pair, entry in attribution.items():
        if pair in pairs:
            for stage in study.INDEXES:
                if stage in entry["class_counts"]:
                    pairs[pair][stage]["class_counts"] = entry["class_counts"][stage]


def locate(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Where, in the record, two (division, month) arrays differ by more than TOLERANCE."""
    if not np.array_equal(np.isnan(a), np.isnan(b)):  # a month on one side only is not "equal", and NaN > x is False
        raise ValueError("the two arrays do not have the same months")
    bad = np.abs(a - b) > TOLERANCE
    episodes = [len(run) for row in bad for run in "".join("x" if v else " " for v in row).split()]
    to_end = [bad.shape[1] - int(row.argmax()) for row in bad if row.any()]  # first differing month to the record's end
    return {
        "months": int(bad.sum()),
        "divisions": int(bad.any(axis=1).sum()),
        "max_abs": float(np.nanmax(np.abs(a - b))),
        "months_in_last_24": int(bad[:, -END:].sum()),
        "episodes": len(episodes),
        "median_episode_months": float(np.median(episodes)) if episodes else None,
        "median_months_from_first_difference_to_end": float(np.median(to_end)) if to_end else None,
        "months_by_month_from_end": bad.sum(axis=0)[::-1].tolist(),  # element 0 is the record's last month
    }


def _closer_to_product(a: np.ndarray, b: np.ndarray, product: np.ndarray) -> dict[str, float]:
    """In the months where a and b differ: the share within 0.05 of the product for each."""
    bad = np.abs(a - b) > TOLERANCE
    ea, eb = np.abs(a - product)[bad], np.abs(b - product)[bad]
    ok = np.isfinite(ea) & np.isfinite(eb)
    return {
        "months": int(ok.sum()),
        "a_within_0.05": float(np.mean(ea[ok] <= 0.05)),
        "b_within_0.05": float(np.mean(eb[ok] <= 0.05)),
    }


def _one_process(executable: Path, soil: Path, fort14: Path, division: str) -> dict[str, np.ndarray]:
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        (directory / FORT14).write_bytes(fort14.read_bytes())
        environment = {**os.environ, "PALMER_DIVISIONS": division}
        prepare = [sys.executable, "-I", str(PRE / "prep.py"), str(study.ROOT), str(soil), str(directory), "supplied"]
        subprocess.run(prepare, check=True, capture_output=True, env=environment)  # nosec B603
        subprocess.run([str(executable)], check=True, capture_output=True, cwd=directory)  # nosec B603
        return study.load_pdi_f_supplied(directory, [division])


def soil_problems(run: Path, soilcnst_sha256: str) -> list[str]:
    """Why the soil files of one pdi.f run are not those of the recorded ``soilcnst.asc``; empty when they are."""
    upstream = run / "../upstream"
    source = upstream / "soilcnst.asc"
    problems = []
    if not source.is_file() or study.contract.sha256_file(source) != soilcnst_sha256:
        problems.append(f"{source} is not the file the run recorded")
    try:  # run.sh derives the division rows from soilcnst.asc and copies them to fort.14
        derived = b"".join(source.read_bytes().splitlines(keepends=True)[SOIL_HEADER_ROWS:])
        for name, path in (("soilcnst_div.asc", upstream / "soilcnst_div.asc"), (FORT14, run / FORT14)):
            if path.read_bytes() != derived:
                problems.append(f"{path} is not the {name} that soilcnst.asc gives")
    except OSError as error:
        problems.append(f"soil files unreadable: {error}")
    return problems


def registered_problems(
    work: Path, runs: dict[str, study.Stages | None], divisions: list[str], recorded: dict[str, Any]
) -> list[str]:
    """Why ``work`` and the checkout are not the run that the manifest ``recorded`` describes; empty when they are."""
    current = study.input_manifest(divisions)
    problems = [] if current["divisions"] == recorded["divisions"] else ["the division list differs"]
    # temps.npy is skipped: only the as-published pdi.f reads it (prep.py without ``supplied``), and the T1 1.0.1 sign
    # fix (#1722) changed 14 of them after the registered run. The supplied-PE run reads pet.npy and precips.npy.
    problems += [
        f"input differs from the run under analysis: {path}"
        for path, digest in current["inputs"].items()
        if not path.endswith("/temps.npy") and recorded["inputs"].get(path) != digest
    ]
    problems += [f"run absent: {name}" for name, stages in runs.items() if stages is None]
    problems += [
        f"{directory}: its provenance is not the recorded one"
        for directory, record in study.run_provenance(work, runs).items()
        if record != recorded["runs"].get(directory)
    ]
    registered = recorded["runs"].get(DOUBLE)
    if registered is None:  # study.py compare leaves an absent run out of the manifest
        return [*problems, f"run not in the manifest: {DOUBLE}"]
    run = study.run_directory(DOUBLE, work)
    executable = run / "pdi"
    if not executable.is_file() or study.contract.sha256_file(executable) != registered["pdi_executable_sha256"]:
        problems.append(f"{executable} is not the file the run under analysis recorded")
    return problems + soil_problems(run, registered["soilcnst_sha256"])


def pdi_per_process(work: Path, results: Path) -> dict[str, Any]:
    divisions = study.all_divisions()
    names = (study.LIBRARY_PDSI, DOUBLE, SINGLE, "nclimdiv")
    runs = {name: study.load_run(name, work, divisions) for name in names}
    manifest = results / study.INPUT_MANIFEST
    if not manifest.is_file():
        raise SystemExit(f"{manifest} is absent: run `study.py compare` first, or name its results directory")
    if problems := registered_problems(work, runs, divisions, study.contract.read_json(manifest)):
        raise SystemExit("not the run under analysis; nothing was run:\n  " + "\n  ".join(problems))
    present = {name: stages for name, stages in runs.items() if stages is not None}
    library, registered, single, nclimdiv = (present[name] for name in names)
    run = study.run_directory(DOUBLE, work)
    executable, soil = run / "pdi", run / "../upstream/soilcnst_div.asc"
    digest = study.contract.sha256_file(executable)
    results.mkdir(parents=True, exist_ok=True)  # after the checks, before 344 processes that would lose their output
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(lambda d: _one_process(executable, soil, run / FORT14, d), divisions))
    alone = {k: np.concatenate([row[k] for row in rows]) for k in ("z", "pdsi", "phdi", "pmdi")}
    document: dict[str, Any] = {
        "pdi_executable_sha256": digest,
        "harness": {k: study._provenance.environment(study.ROOT)[k] for k in ("git_commit", "git_dirty")},
        "tolerance": TOLERANCE,
        "z_max_abs_difference_to_library": locate(alone["z"], library["z"])["max_abs"],
    }
    for index in study.INDEXES:
        document[index] = {
            "registered_single_process_vs_library": locate(registered[index], library[index]),
            "one_process_per_division_vs_library": locate(alone[index], library[index]),
            "registered_vs_one_process_per_division": locate(registered[index], alone[index]),
            "registered_single_precision_vs_double_precision": locate(single[index], registered[index]),
            "registered_run_within_0.05_of_nclimdiv_where_it_differs_from_library": _closer_to_product(
                library[index], registered[index], nclimdiv[index]
            ),
            "same_category_as_nclimdiv_in_the_median_division": {
                name: study.same_category(values[index], nclimdiv[index])
                for name, values in (
                    ("library", library),
                    ("one_process_per_division", alone),
                    ("registered_single_process", registered),
                )
            },
        }
    study.contract.write_json(results / "exploratory-pdi-per-process.json", study.metrics.jsonable(document))
    return document


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("summary", "pdi-per-process"))
    parser.add_argument("results", nargs="?", type=study.contract.path_arg)
    parser.add_argument("--work", type=study.contract.path_arg)
    arguments = parser.parse_args(argv)
    if arguments.command == "summary":
        if arguments.results is None:
            parser.error("summary needs RESULTS_DIR")
        study.contract.write_json(
            arguments.results / "exploratory.json", study.metrics.jsonable(summary(arguments.results))
        )
    else:
        if arguments.work is None:
            parser.error("pdi-per-process needs --work")
        pdi_per_process(arguments.work, arguments.results or arguments.work / "results")


if __name__ == "__main__":
    main()
