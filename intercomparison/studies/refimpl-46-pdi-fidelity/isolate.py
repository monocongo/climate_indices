"""REFIMPL-48 (issue 1942): isolate the value NCEI's pdi.f carries from one climate division into the next.

In the month X1 establishes a wet spell, ``pdi.f`` jumps past the statement that assigns ``PX2(j,m)`` (upstream
line 673) and then copies that element into X2 for the next month (line 748). ``PX2`` is not in the list each
division resets (lines 252-270), so in a run of several divisions the element holds what the previous division left.

This builds variants of the instrumented program that differ from it by the statements in ``VARIANTS`` alone, runs
them and compares the outputs. Each statement goes after a numbered line of the fetched upstream ``pdi.f``. That
line's text is read from the fetched file, so nothing of upstream is stored here, and the variant sources and
executables stay in the work directory. It reuses the REFIMPL-46 and REFIMPL-31 harness (``fidelity.py``,
``../refimpl-31-palmer``) and the recipe that builds ``pdi.f``.

``EXPECTED`` holds the values of the earlier run that issue 1942 reports (Linux, gfortran 13.3.0). They were
committed here before this script was first run on all of the divisions. The results file gives, for each, the value
this run observed and whether it prints as the issue printed it. A value that does not reproduce is recorded; it
does not stop the run. Each original executable must reproduce its four stored index files from its stored inputs.
The per-division processes use the same input rows. The trace build must also reproduce the original index files.
The analysis is exploratory and post hoc: it changes no registered verdict.

usage:
    isolate.py --work DIR [--results DIR] [--allow-dirty]
        needs, in DIR: pdi_f-supplied-dp and pdi_f-published (containers/palmer-ncei-pdi/run.sh), both made from
        this commit with a clean tree and on all of the divisions; builds the variants in DIR/isolation; writes
        RESULTS/isolation.json.
        Without ``--allow-dirty`` it refuses a checkout that has uncommitted files; with it, it still refuses
        modified fixtures.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import os
import subprocess  # nosec B404 # runs gfortran and the executables it builds, with literal arguments and no shell
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity  # noqa: E402
from fidelity import exploratory, study  # noqa: E402

TOLERANCE, REPORTING = fidelity.TOLERANCE, fidelity.REPORTING  # 1e-6 "differs"; 0.005, a change a reader could see
DOUBLE, PUBLISHED = fidelity.DOUBLE, "pdi_f-published"
INDEXES = fidelity.INDEXES
YEARS = study.MONTHS // 12  # rows to a division in fort.10 and fort.11
OUTPUTS = ("fort.21", "fort.22", "fort.23", "fort.24")  # the four index files pdi.f writes
TEMPERATURE, PRECIPITATION = "fort.10", "fort.11"  # the inputs prep.py writes
EXAMPLE = ("4509", 1934, 9)  # the division, year and month that issue 1942 quotes

# run.sh supplied-dp at 5a1e69d0. Extra trace writes can change the read counts without changing any index file.
PATCHED_SHA256 = "1c4054ad48f1f005e6fce1f5242a77b79d0c3c6068d235655139b60f7004f359"

# Upstream line numbers of pdi.f (SHA-256 e0c58ccb...). A variant adds its statements after the numbered line.
RESET = 269  # the last statement of the list that is reset for each division (252-270)
ESTABLISHED = 666  # in the branch where X1 becomes X3, before ASSIGN is called and the PX2 assignment is jumped over
DIVISION_DONE = 783  # after a division's indices are written, before the next division is read
VARIANTS: dict[str, tuple[tuple[int, str], ...]] = {
    # the two that isolate the cause: clear PX2 alone, or clear the other three saved arrays and leave PX2
    "clear-px2": ((RESET, "          px2(j,m)=0.\n"),),
    "clear-ppr-px1-px3": ((RESET, "          ppr(j,m)=0.\n          px1(j,m)=0.\n          px3(j,m)=0.\n"),),
    # three rules for X2 in the establishing month: zero (climate_indices), updated as in any other month (the
    # Wells C++ default) and kept from the month before (the Wells C++ with its -b flag)
    "zero-at-establishment": ((ESTABLISHED, "              PX2(j,m) = 0.\n"),),
    "updated-at-establishment": ((ESTABLISHED, "              PX2(j,m) = AMIN1(.897 * X2 + Z(j,m)/3., 0.)\n"),),
    "kept-at-establishment": ((ESTABLISHED, "              PX2(j,m) = X2\n"),),
    # writes only: each PX2(j,m) the branch leaves unassigned (unit 50), and PX2 as each division leaves it (unit 51)
    "trace": (
        (ESTABLISHED, "              write(50,'(i4.4,2i5,es26.17e3)') kd,j,m,PX2(j,m)\n"),
        (
            DIVISION_DONE,
            "      do jtr=1,nendyr-nbegyr+1\n"
            "        write(51,'(i4.4,i5,12es26.17e3)') kd,jtr,\n"
            "     1    (px2(jtr,mtr),mtr=1,12)\n"
            "      enddo\n",
        ),
    ),
}


def _bounds(prefix: str, rows: Mapping[str, tuple[int | str, ...]]) -> dict[str, int | str]:
    """Paths into the results document for the months, the divisions and the largest difference of each index."""
    keys = ("months_over_tolerance", "divisions_over_tolerance", "max_abs")
    return {
        f"{prefix}/{index}/{key}": value
        for index, values in rows.items()
        for key, value in zip(keys, values, strict=False)
    }


def _rule(pair: str, months: int, largest: str, a: str, b: str, a_closer: int, b_closer: int) -> dict[str, int | str]:
    values = {
        "months": months,
        "max_abs": largest,
        "a_within_0.05": a,
        "b_within_0.05": b,
        "a_closer": a_closer,
        "b_closer": b_closer,
    }
    return {f"x2_rule_in_the_establishing_month/{pair}/{key}": value for key, value in values.items()}


_NONE: dict[str, tuple[int | str, ...]] = dict.fromkeys(INDEXES, (0,))
_VARIANT = "variant_one_process_vs_original_per_division"
EXPECTED_SOURCE = "issue 1942: gfortran 13.3.0, Linux, -O0, fixtures at d62c2868"
# A path into the results document, then the value: an integer, or a string that is the number as the issue printed it.
EXPECTED: dict[str, int | str] = {
    **_bounds(
        "one_process_vs_per_division",
        {"z": (0,), "pdsi": (11491, 307, "3.86"), "phdi": (12313, 305, "3.55"), "pmdi": (15332, 331, "1.70")},
    ),
    **_bounds(f"{_VARIANT}/clear-px2", _NONE),
    **_bounds(f"{_VARIANT}/clear-ppr-px1-px3", {"pdsi": (11491,), "phdi": (12313,), "pmdi": (15332,)}),
    **_bounds(f"{_VARIANT}/zero-at-establishment", _NONE),
    **_bounds(
        "forward_vs_reversed_division_order",
        {"pdsi": (19050, 336, "3.86"), "phdi": (20231, 335, "3.55"), "pmdi": (25481, 343, "1.70")},
    ),
    "trace/reads": 20859,
    "trace/equal_to_what_the_previous_division_left": 20859,
    "trace/nonzero": 4056,
    "trace/nonzero_in_the_first_division": 0,
    "trace/outputs_equal_the_original": True,  # not from the issue: the trace build must leave the output alone
    **_bounds("O2_vs_O0/original", {"z": (0,), **_NONE}),
    **_bounds("O2_vs_O0/clear-px2", {"z": (0,), **_NONE}),
    "as_published/one_process_vs_per_division/pdsi/months_over_tolerance": 10493,
    "as_published/pdsi_class_changes/upper_inclusive": 2649,
    "as_published/pdsi_within_0.05_of_nclimdiv_where_they_differ/a_within_0.05": "0.265",  # one process
    "as_published/pdsi_within_0.05_of_nclimdiv_where_they_differ/b_within_0.05": "0.881",  # one process per division
    "as_published/example/one_process": "-3.85",
    "as_published/example/per_division": "0.01",
    "as_published/example/nclimdiv": "0.01",
    **_rule("zero_vs_updated", 201, "0.11", "0.816", "0.657", 114, 87),
    **_rule("zero_vs_kept", 15468, "4.57", "0.891", "0.238", 13536, 1932),
    **_rule("updated_vs_kept", 15487, "4.57", "0.888", "0.239", 13542, 1945),
}


# --- building and running ---------------------------------------------------


def variant(source: str, upstream: str, inserts: Sequence[tuple[int, str]]) -> str:
    """``source`` with each text added after the one line that equals the numbered line of ``upstream``."""
    lines = source.splitlines(keepends=True)
    anchors = upstream.splitlines(keepends=True)
    for number, text in inserts:
        found = [index for index, line in enumerate(lines) if line == anchors[number - 1]]
        if len(found) != 1:
            raise SystemExit(f"upstream line {number} matches {len(found)} lines of the patched source, expected 1")
        lines.insert(found[0] + 1, text)
    return "".join(lines)


def build(source: str, name: str, flags: Sequence[str], directory: Path) -> Path:
    (directory / f"{name}.f").write_text(source)
    command = ["gfortran", *flags, "-o", name, f"{name}.f"]
    subprocess.run(command, check=True, cwd=directory)  # nosec B603 B607 # gfortran from PATH, as run.sh uses it
    return directory / name


def blocks(text: str) -> list[str]:
    """The rows of fort.10 or fort.11 as one string per division, in file order."""
    rows = text.splitlines(keepends=True)
    out = ["".join(rows[start : start + YEARS]) for start in range(0, len(rows), YEARS)]
    if len(rows) % YEARS or any(len({row[:4] for row in block.splitlines()}) != 1 for block in out):
        raise SystemExit(f"not {YEARS} rows to a division")
    return out


def reverse(text: str) -> str:
    """The same rows with the divisions in the opposite order."""
    return "".join(reversed(blocks(text)))


def execute(executable: Path, soil: Path, temperature: str, precipitation: str, load: Callable[[Path], Any]) -> Any:
    """Run one executable on these inputs in a scratch directory, and return what ``load`` reads there."""
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        (directory / TEMPERATURE).write_text(temperature)
        (directory / PRECIPITATION).write_text(precipitation)
        (directory / exploratory.FORT14).write_bytes(soil.read_bytes())
        subprocess.run([str(executable)], check=True, capture_output=True, cwd=directory)  # nosec B603
        return load(directory)


def per_division(
    executable: Path,
    soil: Path,
    temperature: str,
    precipitation: str,
    divisions: Sequence[str],
    load: Callable[[Path, Sequence[str]], study.Stages],
) -> study.Stages:
    """One process per division, each on the rows the one-process run read for that division."""

    def one(job: tuple[str, str, str]) -> study.Stages:
        division, rows_t, rows_p = job
        stages: study.Stages = execute(executable, soil, rows_t, rows_p, lambda directory: load(directory, [division]))
        return stages

    jobs = zip(divisions, blocks(temperature), blocks(precipitation), strict=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(one, jobs))
    return {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}


def changed_outputs(directory: Path, original: Path) -> list[str]:
    """The index files of ``directory`` that are not byte for byte those of ``original``, in the order of OUTPUTS."""
    return [name for name in OUTPUTS if (directory / name).read_bytes() != (original / name).read_bytes()]


def check_rerun(run: Path) -> None:
    """Refuse a run whose stored files are not what its ``pdi`` makes of its own inputs.

    Both comparisons use the stored one-process outputs. A change to an input or output after ``run.sh``
    could otherwise look like an effect of running the divisions apart.
    """
    changed = execute(
        run / "pdi",
        run / exploratory.FORT14,
        (run / TEMPERATURE).read_text(),
        (run / PRECIPITATION).read_text(),
        lambda rerun: changed_outputs(rerun, run),
    )
    if changed:
        raise SystemExit(
            f"{run}: pdi run again on its own {TEMPERATURE}, {PRECIPITATION} and {exploratory.FORT14} "
            f"does not give back {', '.join(changed)}"
        )


def load_trace(directory: Path, original: Path) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """The trace build's two units: the reads, PX2 as each division left it, and the division ids in run order.

    The trace build adds writes only, so its index files must be byte for byte those of ``original``, the run whose
    source every variant is built from. If one is not, that source did not make the run's output, and no comparison
    of a variant with the run would mean anything: refused.
    """
    if changed := changed_outputs(directory, original):
        raise SystemExit(
            f"the trace build's {changed[0]} is not the run's: pdi_patched.f did not make the run's output"
        )
    reads = np.loadtxt(directory / "fort.50", ndmin=2).reshape(-1, 4)
    left = np.loadtxt(directory / "fort.51", ndmin=2)
    return reads, left[:, 2:].reshape(-1, YEARS, 12), [int(row[0]) for row in left[::YEARS]]


# --- measures ---------------------------------------------------------------


def trace_check(reads: np.ndarray, left: np.ndarray, ids: Sequence[int]) -> dict[str, int]:
    """How many unassigned reads of PX2 hold what the previous division left in that element.

    ``reads`` has one row per read: division id, year index and month (both from 1), value. ``left`` is PX2 as
    each division left it, (division, year, month), in the order the divisions ran, which ``ids`` names. The first
    division has no predecessor, so what it reads is compared with zero.
    """
    before = np.concatenate([np.zeros_like(left[:1]), left[:-1]])
    row = np.array([ids.index(int(division)) for division in reads[:, 0]], dtype=np.intp)
    value = reads[:, 3]
    expected = before[row, reads[:, 1].astype(np.intp) - 1, reads[:, 2].astype(np.intp) - 1]
    return {
        "reads": int(value.size),
        "equal_to_what_the_previous_division_left": int((value == expected).sum()),
        "nonzero": int((value != 0).sum()),
        "reads_in_the_first_division": int((row == 0).sum()),
        "nonzero_in_the_first_division": int((value[row == 0] != 0).sum()),
    }


def compare_rules(a: np.ndarray, b: np.ndarray, product: np.ndarray) -> dict[str, Any]:
    """Two rules' PDSI where they differ by more than REPORTING: how many months, and which is nearer the product.

    A month with a value under one rule only has no difference to measure. It is in none of the other counts, so it
    is counted on its own.
    """
    gap = fidelity._gap(a, b)
    over = gap > REPORTING
    error_a, error_b = np.abs(a - product)[over], np.abs(b - product)[over]
    known = np.isfinite(error_a) & np.isfinite(error_b)
    return {
        "months": int(over.sum()),
        "max_abs": float(gap.max()),
        "value_under_one_rule_only": int((np.isfinite(a) != np.isfinite(b)).sum()),
        "months_with_product": int(known.sum()),
        "a_within_0.05": float(np.mean(error_a[known] <= 0.05)),
        "b_within_0.05": float(np.mean(error_b[known] <= 0.05)),
        "a_closer": int((error_a[known] < error_b[known]).sum()),
        "b_closer": int((error_b[known] < error_a[known]).sum()),
    }


def class_changes(a: np.ndarray, b: np.ndarray) -> dict[str, int]:
    """Months whose Palmer class differs, where both have a value, under each boundary rule.

    ``upper_inclusive`` is the protocol's rule. A value printed with two decimals is often exactly on a class
    boundary, so the count depends on the rule, and the earlier run did not record which one it used.
    """
    both = np.isfinite(a) & np.isfinite(b)
    edges = study.PDSI_EDGES
    return {
        rule: int((study.metrics.classify(a[both], edges, rule) != study.metrics.classify(b[both], edges, rule)).sum())
        for rule in ("upper_inclusive", "lower_inclusive")
    }


def check(document: Mapping[str, Any], expected: Mapping[str, int | str]) -> dict[str, dict[str, Any]]:
    """Each expected value beside the observed one, which its ``/``-separated path finds in ``document``.

    An integer is reproduced when the observed value equals it. A string is a number as the issue printed it: it is
    reproduced when the observed value prints the same with that many decimals.
    """
    out: dict[str, dict[str, Any]] = {}
    for path, want in expected.items():
        got: Any = document
        for key in path.split("/"):
            got = got[key]
        same = got == want if isinstance(want, int) else format(got, f".{len(want.partition('.')[2])}f") == want
        out[path] = {"observed": got, "expected": want, "reproduced": bool(same)}
    return out


# --- the run ----------------------------------------------------------------


def _input_problems(records: dict[str, dict[str, Any]], runs: dict[str, Path], divisions: Sequence[str]) -> list[str]:
    """Why the two pdi.f runs are not what the variants can be built from and compared with."""
    command = ["gfortran", "--version"]
    version = subprocess.run(command, check=True, capture_output=True, text=True)  # nosec B603 B607
    compiler = version.stdout.splitlines()[0]
    problems = []
    for name, record in records.items():
        run = runs[name]
        if study.contract.sha256_file(run / "pdi") != record["pdi_executable_sha256"]:
            problems.append(f"{name}: the executable is not the one its provenance names")
        # the variants' line numbers are those of this file
        if study.contract.sha256_file(run / "../upstream/pdi.f") != record["pdi_f_sha256"]:
            problems.append(f"{name}: upstream/pdi.f is not the file the run recorded")
        if record["gfortran"] != compiler:
            problems.append(f"{name}: built by {record['gfortran']!r}; the variants would be built by {compiler!r}")
        if study._run_divisions(run) != list(divisions):
            problems.append(
                f"{name}: it did not run the {len(divisions)} divisions of the study (PALMER_DIVISIONS must be unset)"
            )
    for key in ("pdi_f_sha256", "soilcnst_sha256"):
        if records[DOUBLE][key] != records[PUBLISHED][key]:
            problems.append(f"the two pdi.f runs used different {key}")
    if study.contract.sha256_file(runs[DOUBLE] / "pdi_patched.f") != PATCHED_SHA256:
        problems.append(f"{DOUBLE}: pdi_patched.f is not the instrumented source for this study")
    if "-O0" not in str(records[DOUBLE]["gfortran_flags"]).split():
        problems.append(f"{DOUBLE}: not built with -O0, so there is no flag to change for the -O2 builds")
    return problems


def isolate(work: Path, results: Path, allow_dirty: bool) -> dict[str, Any]:
    started_at = study._provenance.snapshot(study.ROOT)
    harness = study._provenance.environment(study.ROOT)
    if harness["git_dirty"] and not allow_dirty:
        raise SystemExit("the checkout has uncommitted files; commit them first, or pass --allow-dirty")
    if fidelity.fixtures_modified():
        raise SystemExit("tests/fixture differs from HEAD, which every run reads; --allow-dirty covers code only")
    commit = str(harness["git_commit"])
    records = {
        DOUBLE: fidelity._check_run(work, DOUBLE, commit, "supplied-dp"),
        PUBLISHED: fidelity._check_run(work, PUBLISHED, commit, "published"),
    }
    runs = {name: study.run_directory(name, work) for name in records}
    divisions = study.all_divisions()  # a run of some of them is refused: every count here is over all of them
    if problems := _input_problems(records, runs, divisions):
        raise SystemExit("the pdi.f runs cannot be used:\n  " + "\n  ".join(problems))
    for run in runs.values():
        check_rerun(run)

    # the variants: the run's own source and flags, so that the inserted statements are the only difference
    flags = str(records[DOUBLE]["gfortran_flags"]).split()
    optimized = ["-O2" if flag == "-O0" else flag for flag in flags]
    directory = work / "isolation"
    directory.mkdir(exist_ok=True)
    patched = (runs[DOUBLE] / "pdi_patched.f").read_text()
    upstream = (runs[DOUBLE] / "../upstream/pdi.f").read_text()
    sources = {name: variant(patched, upstream, inserts) for name, inserts in VARIANTS.items()}
    executables = {name: build(source, name, flags, directory) for name, source in sources.items()}
    executables["original-O2"] = build(patched, "original-O2", optimized, directory)
    executables["clear-px2-O2"] = build(sources["clear-px2"], "clear-px2-O2", optimized, directory)

    soil = runs[DOUBLE] / exploratory.FORT14
    temperature, precipitation = ((runs[DOUBLE] / name).read_text() for name in (TEMPERATURE, PRECIPITATION))

    def supplied(run: Path) -> study.Stages:
        return study.load_pdi_f_supplied(run, divisions)

    original = supplied(runs[DOUBLE])  # all of the divisions in one process, as run.sh ran them
    alone = per_division(runs[DOUBLE] / "pdi", soil, temperature, precipitation, divisions, study.load_pdi_f_supplied)
    one = {
        name: execute(executable, soil, temperature, precipitation, supplied)
        for name, executable in executables.items()
        if name != "trace"
    }
    backwards = execute(runs[DOUBLE] / "pdi", soil, reverse(temperature), reverse(precipitation), supplied)
    reads, left, ids = execute(
        executables["trace"], soil, temperature, precipitation, lambda run: load_trace(run, runs[DOUBLE])
    )
    if ids != [int(division) for division in divisions]:
        raise SystemExit("the trace build did not run the divisions in the order of divisions.json")

    published = study.load_pdi_f_published(runs[PUBLISHED], divisions)
    published_alone = per_division(
        runs[PUBLISHED] / "pdi",
        runs[PUBLISHED] / exploratory.FORT14,
        (runs[PUBLISHED] / TEMPERATURE).read_text(),
        (runs[PUBLISHED] / PRECIPITATION).read_text(),
        divisions,
        study.load_pdi_f_published,
    )
    product = study.load_nclimdiv(divisions)["pdsi"]

    def table(a: study.Stages, b: study.Stages) -> dict[str, Any]:
        return {key: fidelity._bounds(a[key], b[key], divisions) for key in ("z", *INDEXES)}

    row, month = divisions.index(EXAMPLE[0]), (EXAMPLE[1] - study.START_YEAR) * 12 + EXAMPLE[2] - 1
    rules = {name: one[f"{name}-at-establishment"]["pdsi"] for name in ("zero", "updated", "kept")}
    document: dict[str, Any] = {
        "harness": {key: harness[key] for key in ("git_commit", "git_dirty")},
        "platform": harness["platform"],
        "divisions": len(divisions),
        "tolerance": TOLERANCE,
        "reporting_precision": REPORTING,
        "pdi_f_sha256": records[DOUBLE]["pdi_f_sha256"],
        "soilcnst_sha256": records[DOUBLE]["soilcnst_sha256"],
        "compiler": {name: {k: record[k] for k in ("gfortran", "gfortran_flags")} for name, record in records.items()},
        "optimized_flags": " ".join(optimized),
        "executables": {
            **{name: record["pdi_executable_sha256"] for name, record in records.items()},
            **{name: study.contract.sha256_file(path) for name, path in executables.items()},
        },
        "inserted": {
            name: [{"after_upstream_line": number, "statements": text.splitlines()} for number, text in inserts]
            for name, inserts in VARIANTS.items()
        },
        "one_process_vs_per_division": table(original, alone),
        _VARIANT: {
            name: table(one[name], alone) for name in ("clear-px2", "clear-ppr-px1-px3", "zero-at-establishment")
        },
        "forward_vs_reversed_division_order": table(original, backwards),
        # load_trace refused a trace build whose index files were not the run's
        "trace": {**trace_check(reads, left, ids), "outputs_equal_the_original": True},
        "O2_vs_O0": {
            "original": table(one["original-O2"], original),
            "clear-px2": table(one["clear-px2-O2"], one["clear-px2"]),
        },
        "as_published": {
            "one_process_vs_per_division": table(published, published_alone),
            "pdsi_class_changes": class_changes(published["pdsi"], published_alone["pdsi"]),
            # a is the one-process run, b the run of one process per division
            "pdsi_within_0.05_of_nclimdiv_where_they_differ": exploratory._closer_to_product(
                published["pdsi"], published_alone["pdsi"], product
            ),
            "example": {
                "division": EXAMPLE[0],
                "year": EXAMPLE[1],
                "month": EXAMPLE[2],
                "one_process": float(published["pdsi"][row, month]),
                "per_division": float(published_alone["pdsi"][row, month]),
                "nclimdiv": float(product[row, month]),
            },
        },
        # a is the first rule named, b the second
        "x2_rule_in_the_establishing_month": {
            f"{a}_vs_{b}": compare_rules(rules[a], rules[b], product) for a, b in itertools.combinations(rules, 2)
        },
        "expected_source": EXPECTED_SOURCE,
    }
    document["expectations"] = check(document, EXPECTED)
    if study._provenance.snapshot(study.ROOT) != started_at or fidelity.fixtures_modified():
        raise SystemExit("the checkout or its fixtures changed during the run; nothing written")
    results.mkdir(parents=True, exist_ok=True)  # NOSONAR (S8707)
    study.contract.write_json(results / "isolation.json", study.metrics.jsonable(document))
    return document


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", required=True, type=study.contract.path_arg)
    parser.add_argument("--results", type=study.contract.path_arg, default=fidelity.RESULTS)
    parser.add_argument("--allow-dirty", action="store_true")
    arguments = parser.parse_args(argv)
    expectations = isolate(arguments.work, arguments.results, arguments.allow_dirty)["expectations"]
    missed = {path: entry for path, entry in expectations.items() if not entry["reproduced"]}
    print(f"{len(expectations) - len(missed)} of {len(expectations)} expected values reproduced")
    for path, entry in missed.items():
        print(f"  not reproduced: {path}: observed {entry['observed']}, expected {entry['expected']}")


if __name__ == "__main__":
    main()
