"""Two climate divisions that give ``pdi.f`` another answer when their order changes (issue 2050, post hoc).

In the month X1 establishes a wet spell, ``pdi.f`` does not assign ``PX2(j,m)``, and the next month reads it (see
``isolate.py``). Every other month assigns the element, so what it holds is from the last earlier division that did not
establish a wet spell in that month, which need not be the division just before.

The pair is not searched for. In the run of all the divisions, the largest PDSI difference between the program as
published and the program with ``PX2`` cleared for each division is in one month of one division. The pair is that
division and the one that wrote the value its run of differing months starts from. The two then run alone in four ways:
in both orders, each with the published program and with the array cleared. "Published" means the program's own
statements, in the double-precision build that reads the PE of the comparison.

A month differs when the gap is over 1e-6, the limit set before ``isolate.py`` ran; the count over 0.005, which a
reader of two decimals could see, is beside it (approved by the maintainer before this ran, post hoc).

usage:
    order_pair.py --work DIR [--results DIR] [--allow-dirty]
        DIR is the work directory of the v3.4.1 rerun (see ``../refimpl-31-palmer/rebuilt.py``). Needs the gfortran
        that built its runs. Writes RESULTS/order-pair-v3.4.1.json.
"""

from __future__ import annotations

import argparse
import collections
import subprocess  # nosec B404 # asks gfortran for its version, with literal arguments and no shell
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / name) for name in ("palmer-matched-inputs", "palmer-recursion-categories")]
sys.path.insert(0, str(HERE))
import isolate  # noqa: E402
import matched  # noqa: E402
import rebuilt  # noqa: E402
from categories import category  # noqa: E402
from isolate import DOUBLE, INDEXES, REPORTING, TOLERANCE, exploratory, study  # noqa: E402

NAME = "order-pair-v3.4.1.json"
STORED = HERE / "results/isolation-v3.4.1.json"
CLEARED = "clear-px2"
PLACES = 6  # decimals stored


class Run(NamedTuple):
    """One process: the divisions in run order, their indices, and every read of an unassigned PX2."""

    divisions: tuple[str, ...]
    stages: study.Stages  # name -> (division in run order, month)
    reads: dict[tuple[int, int], float]  # (position in the run, month index) -> the value read


def month_name(index: int) -> str:
    return f"{study.START_YEAR + index // 12}-{index % 12 + 1:02d}"


def writer(reads: Mapping[tuple[int, int], float], position: int, month: int) -> int | None:
    """The last earlier division that assigned the element, or None when none did since the program started."""
    return next((p for p in range(position - 1, -1, -1) if (p, month) not in reads), None)


def spans(differs: np.ndarray) -> list[tuple[int, int]]:
    """Each unbroken run of True, as a half-open pair of month indices."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], differs, [False])).astype(int)))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def source_read(run: Run, position: int, month: int) -> int:
    """The month of the last nonzero unassigned read before the first differing month ``month``."""
    months = [m for (p, m), value in run.reads.items() if p == position and m < month and value != 0]
    if not months:
        raise SystemExit(f"{run.divisions[position]}: {month_name(month)} differs, but no earlier read is nonzero")
    return max(months)


class Program:
    """The three builds and the inputs of the registered double-precision run."""

    def __init__(self, work: Path, directory: Path) -> None:
        self.run_directory = study.run_directory(DOUBLE, work)
        record = study.contract.read_json(self.run_directory / "provenance.json")
        command = ["gfortran", "--version"]
        version = subprocess.run(command, check=True, capture_output=True, text=True)  # nosec B603 B607
        if record["gfortran"] != version.stdout.splitlines()[0]:
            raise SystemExit(f"the run was built by {record['gfortran']}, which is not the gfortran on the path")
        published = self.run_directory / "pdi"
        if study.contract.sha256_file(published) != record["pdi_executable_sha256"]:
            raise SystemExit("the executable is not the one that its provenance names")
        if study.contract.sha256_file(self.run_directory / "pdi_patched.f") != isolate.PATCHED_SHA256:
            raise SystemExit("pdi_patched.f is not the instrumented source of isolate.py")
        isolate.check_rerun(self.run_directory)
        source = (self.run_directory / "pdi_patched.f").read_text()
        upstream = (self.run_directory / "../upstream/pdi.f").read_text()
        flags = str(record["gfortran_flags"]).split()
        self.executables = {"published": published}
        for name in ("trace", CLEARED):
            edited = isolate.variant(source, upstream, isolate.VARIANTS[name])
            self.executables[name] = isolate.build(edited, name, flags, directory)
        self.record = {key: record[key] for key in ("gfortran", "gfortran_flags", "pdi_f_sha256", "soilcnst_sha256")}
        self.record["executables"] = {n: study.contract.sha256_file(p) for n, p in self.executables.items()}
        self.soil = self.run_directory / exploratory.FORT14
        self.rows = [
            dict(zip(study.all_divisions(), isolate.blocks((self.run_directory / name).read_text()), strict=True))
            for name in (isolate.TEMPERATURE, isolate.PRECIPITATION)
        ]

    def _execute(self, name: str, divisions: Sequence[str], load: Any) -> Any:
        temperature, precipitation = ("".join(rows[d] for d in divisions) for rows in self.rows)
        return isolate.execute(self.executables[name], self.soil, temperature, precipitation, load)

    def __call__(self, name: str, divisions: Sequence[str]) -> Run:
        """``published`` or the cleared build on these divisions, in this order, in one process."""
        stages = self._execute(name, divisions, lambda d: study.load_pdi_f_supplied(d, divisions))
        reads: dict[tuple[int, int], float] = {}
        if name == "published":
            files = self._execute(name, divisions, lambda d: [(d / f).read_bytes() for f in isolate.OUTPUTS])

            def traced(directory: Path) -> np.ndarray:
                if [(directory / f).read_bytes() for f in isolate.OUTPUTS] != files:
                    raise SystemExit("the trace build changed the output")
                rows: np.ndarray = np.loadtxt(directory / "fort.50", ndmin=2).reshape(-1, 4)
                return rows

            positions = {int(d): p for p, d in enumerate(divisions)}
            for division, year, month, value in self._execute("trace", divisions, traced):
                reads[positions[int(division)], int((year - 1) * 12 + month - 1)] = float(value)
        return Run(tuple(divisions), stages, reads)


def choose(published: Run, cleared: Run) -> dict[str, Any]:
    """The pair, by the rule in the module's docstring."""
    gap = np.abs(published.stages["pdsi"] - cleared.stages["pdsi"])
    position, peak = (int(i) for i in np.unravel_index(gap.argmax(), gap.shape))
    start, stop = next(s for s in spans(gap[position] > TOLERANCE) if s[0] <= peak < s[1])
    read = source_read(published, position, start)
    wrote = writer(published.reads, position, read)
    if wrote is None:
        raise SystemExit("the value was not written by a division")
    return {
        "pair": [published.divisions[wrote], published.divisions[position]],
        "largest_difference": {
            "division": published.divisions[position],
            "month": month_name(peak),
            "published": round(float(published.stages["pdsi"][position, peak]), PLACES),
            "cleared": round(float(cleared.stages["pdsi"][position, peak]), PLACES),
        },
        "first_differing_month": month_name(start),
        "last_differing_month": month_name(stop - 1),
        "value_read": published.reads[position, read],
        "read_in": month_name(read),
        "written_by": published.divisions[wrote],
        "divisions_back": position - wrote,
    }


def distances(run: Run) -> dict[str, Any]:
    """How many divisions back the value of each unassigned read was written, over the run of all the divisions."""
    every: collections.Counter[int] = collections.Counter()
    nonzero: collections.Counter[int] = collections.Counter()
    never = 0
    for (position, month), value in run.reads.items():
        wrote = writer(run.reads, position, month)
        if wrote is None:
            if value != 0:
                raise SystemExit("an element that no division wrote is not zero in this build")
            never += 1
            continue
        every[position - wrote] += 1
        nonzero[position - wrote] += value != 0
    return {
        "reads": len(run.reads),
        "never_written": never,
        "by_divisions_back": {str(k): every[k] for k in sorted(every)},
        "nonzero_by_divisions_back": {str(k): nonzero[k] for k in sorted(nonzero) if nonzero[k]},
    }


def counts(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    gap = np.abs(a - b)
    months = np.flatnonzero(gap > TOLERANCE)
    return {
        "months_over_1e-6": len(months),
        "months_over_0.005": int((gap > REPORTING).sum()),
        "max_abs": round(float(gap.max()), PLACES),
        "first": month_name(int(months[0])) if len(months) else None,
        "last": month_name(int(months[-1])) if len(months) else None,
    }


def one_order(published: Run, cleared: Run, alone: dict[str, Run]) -> dict[str, Any]:
    """What changes in each division of one order when the array is cleared, and the reads behind it."""
    out: dict[str, Any] = {"order": list(published.divisions), "divisions": {}}
    for position, division in enumerate(published.divisions):
        for index in INDEXES:
            single = alone[division].stages[index][0]
            if np.abs(cleared.stages[index][position] - single).max() > TOLERANCE:
                raise SystemExit(f"{division}: with the array cleared, {index} is not that of a process of its own")
        a, b = (run.stages["pdsi"][position] for run in (published, cleared))
        episodes = []
        for start, stop in spans(np.abs(a - b) > TOLERANCE):
            read = source_read(published, position, start)
            wrote = writer(published.reads, position, read)
            episodes.append(
                {
                    "first": month_name(start),
                    "last": month_name(stop - 1),
                    "read_in": month_name(read),
                    "value_read": published.reads[position, read],
                    "written_by": None if wrote is None else published.divisions[wrote],
                }
            )
        mine = {month: value for (p, month), value in published.reads.items() if p == position}
        changed = np.any(
            [np.abs(published.stages[i][position] - cleared.stages[i][position]) > TOLERANCE for i in INDEXES], axis=0
        )
        out["divisions"][division] = {
            **{index: counts(published.stages[index][position], cleared.stages[index][position]) for index in INDEXES},
            "pdsi_months_in_another_class": int((category(a) != category(b)).sum()),
            "unassigned_reads": len(mine),
            "unassigned_reads_not_zero": sum(value != 0 for value in mine.values()),
            "pdsi_episodes": episodes,
            "changed_months": [
                {"month": month_name(int(m))}
                | {
                    name: {index: round(float(run.stages[index][position, m]), PLACES) + 0.0 for index in INDEXES}
                    for name, run in (("published", published), ("cleared", cleared))
                }
                for m in np.flatnonzero(changed)
            ],
        }
    return out


def document(work: Path, directory: Path) -> dict[str, Any]:
    arrays = rebuilt.accept(work)
    program = Program(work, directory)
    divisions = study.all_divisions()
    published, cleared = program("published", divisions), program(CLEARED, divisions)
    stored = study.contract.read_json(STORED)
    months = int((np.abs(published.stages["pdsi"] - cleared.stages["pdsi"]) > TOLERANCE).sum())
    for what, value, expected in (
        ("PDSI months", months, stored["one_process_vs_per_division"]["pdsi"]["months_over_tolerance"]),
        ("unassigned reads", len(published.reads), stored["trace"]["reads"]),
        ("nonzero reads", sum(v != 0 for v in published.reads.values()), stored["trace"]["nonzero"]),
    ):
        if value != expected:
            raise SystemExit(f"{what}: {value}, the stored v3.4.1 record has {expected}")
    chosen = choose(published, cleared)
    pair = chosen["pair"]
    alone = {d: program("published", [d]) for d in pair}
    return {
        "schema_version": 1,
        "post_hoc": True,
        "arrays": arrays,
        "program": program.record,
        "limits": {"differs": TOLERANCE, "visible": REPORTING},
        "all_divisions": {"pdsi_months_over_1e-6": months, "choice": chosen, "unassigned_reads": distances(published)},
        "runs": [one_order(program("published", o), program(CLEARED, o), alone) for o in (pair, pair[::-1])],
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run two divisions through pdi.f in both orders.")
    parser.add_argument("--work", type=study.contract.path_arg, required=True)
    parser.add_argument("--results", type=study.contract.path_arg, default=HERE / "results")
    parser.add_argument("--allow-dirty", action="store_true")
    arguments = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as directory:
        matched.write_record(
            arguments.results / NAME,
            lambda: document(arguments.work.resolve(), Path(directory)),
            allow_dirty=arguments.allow_dirty,
        )


if __name__ == "__main__":
    main()
