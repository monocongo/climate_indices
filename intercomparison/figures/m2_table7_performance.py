"""Manuscript 2, performance table: how fast the library's ``pdsi()`` is, and against what (REFIMPL-35).

Three blocks of rows, never combined into one multiple: vectorization (a per-cell loop against the Spatial
Block, per backend), the compiled kernel (Python against Rust, per workload and mode) and the other
implementations on the 344 divisions, with the library's divisions loop as the reference. Every value is
read from the three ``benchmarks/results/palmer_performance_*.json`` files: medians, minima and maxima from
each row's ``summary``, stage times from its samples. A cell that cannot be separated reads "not separable".
Manuscript 2 reports the standard family only, so no ``scpdsi`` or ``ktripa`` row is read. The table carries
its own notes (hardware, repetitions, equivalence rule, footnotes), so the caption states no number.
"""

from __future__ import annotations

import re
import statistics
from pathlib import Path
from typing import Any

from _pipeline import (
    MIDRULE,
    STUDY35,
    Ledger,
    count,
    is_number,
    performance,
    performance_row,
    rel,
    sig,
    tex,
    write_table,
)

NOT_SEPARABLE = "not separable"
LIBRARY = {"implementation": "climate_indices", "index": "pdsi"}
BACKENDS = (("python", "Python"), ("rust", "Rust"))
SIZES = (  # workload, result file, the mode of its first row, label of its size
    ("series", "library", "loop", "{n} series"),
    ("divisions", "library", "loop", "{n} divisions"),
    ("subset", "grid", "loop", "{n}-cell subset"),
    ("grid", "grid", "block", "{n}-cell grid"),
)
SAME_RUN = ("revision", "repetitions", "equivalence")
SAME_HARDWARE = ("platform", "python", "numpy", "processor", "memory_bytes", "logical_cpus", "core_levels")
DIVISIONS = {"workload": "divisions", "mode": "loop"}


def _same_run(docs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The first file, once the three agree on revision, repetitions, equivalence rule and hardware."""
    first = next(iter(docs.values()))
    for command, doc in docs.items():
        hardware, revision = doc.get("hardware"), doc.get("revision")
        if (
            not isinstance(hardware, dict)
            or not isinstance(revision, dict)
            or not isinstance(revision.get("commit"), str)
            or not re.fullmatch(r"[0-9a-f]{40}", revision["commit"])
            or not isinstance(hardware.get("core_levels"), list)
            or not all(
                isinstance(level, dict)
                and isinstance(level.get("name"), str)
                and type(level.get("physical_cores")) is int
                for level in hardware["core_levels"]
            )
            or not all(isinstance(hardware.get(k), str) for k in ("processor", "platform", "python", "numpy"))
            or not all(type(hardware.get(k)) is int for k in ("logical_cpus", "memory_bytes"))
            or not isinstance(doc.get("equivalence"), str)
            or any(k not in doc or doc[k] != first[k] for k in SAME_RUN)
            or any(k not in hardware or hardware[k] != first["hardware"][k] for k in SAME_HARDWARE)
        ):
            raise SystemExit(
                f"palmer_performance_{command}: revision, repetitions, equivalence or hardware differ or are missing or mistyped"
            )
    if first["revision"].get("dirty") is not False:
        raise SystemExit("the performance results were not measured at a clean commit")
    return first


class _Cells:
    """The table's cells, each recorded in the ledger once however many blocks show it."""

    def __init__(self, ledger: Ledger, files: dict[str, tuple[Path, dict[str, Any]]]) -> None:
        self.ledger, self.files = ledger, files
        self.seen: dict[str, tuple[float, str]] = {}
        self.sizes: dict[str, tuple[Any, Any]] = {}

    def row(self, command: str, **match: Any) -> tuple[Path, int, dict[str, Any]]:
        """The one row matching ``match``; a timed row must also have passed its equivalence check."""
        path, doc = self.files[command]
        i, row = performance_row(doc, **match)
        if match.get("mode") != "start-up" and row.get("equivalence_passed") is not True:
            raise SystemExit(f"{rel(path)} rows.{i}: its output did not pass the equivalence check")
        if "workload" in match:  # every row of a workload covers the same series and months
            size = (row.get("n_series"), row.get("n_months"))
            if not all(type(n) is int for n in size) or self.sizes.setdefault(match["workload"], size) != size:
                raise SystemExit(f"{rel(path)} rows.{i}: it does not cover the other {match['workload']} rows' size")
        return path, i, row

    def stored(self, key: str, command: str, field: str = "median_s", **match: Any) -> tuple[float, str]:
        """A summary value (``median_s``, ``min_s`` or ``max_s``) of the row ``match``, to three significant figures."""
        if key not in self.seen:
            path, i, row = self.row(command, **match)
            value = row["summary"][field]
            self.seen[key] = (value, self.ledger.add(key, value, sig(value, 3), path, f"rows.{i}.summary.{field}"))
        return self.seen[key]

    def ratio(self, key: str, command: str, top: tuple[float, str], bottom: tuple[float, str], how: str) -> str:
        value = top[0] / bottom[0]
        return self.ledger.derive(f"perf-{key}", value, sig(value, 3), [self.files[command][0]], how)

    def stage(self, base: str, command: str, field: str, **match: Any) -> str:
        """The median over the repetitions of a stage time, or "not separable" where the row says it is."""
        path, i, row = self.row(command, **match)
        samples = row["samples"]
        if all(is_number(sample.get(field)) and sample[field] >= 0 for sample in samples):
            value = statistics.median(sample[field] for sample in samples)
            key = f"perf-{base}-{field.removesuffix('_s').replace('_', '-')}"
            return self.ledger.derive(
                key, value, sig(value, 3), [path], f"median of {field} over the samples of rows.{i}"
            )
        if all(field not in sample and NOT_SEPARABLE in str(sample.get("stages")) for sample in samples):
            return NOT_SEPARABLE
        raise SystemExit(f"{rel(path)} rows.{i}: no {field} and no statement that it is not separable")


def _vectorization(cells: _Cells, sizes: dict[str, str]) -> list[list[str]]:
    rows = [
        [
            r"\multicolumn{7}{l}{\emph{Vectorization}, \texttt{pdsi()}: a per-cell loop against the Spatial Block (seconds)}"
        ],
        ["", "Loop median", "Block median", "Ratio"],
    ]
    for workload, command in (("divisions", "library"), ("subset", "grid")):
        for backend, name in BACKENDS:
            match = {**LIBRARY, "workload": workload, "backend": backend}
            loop = cells.stored(f"perf-{workload}-loop-{backend}", command, mode="loop", **match)
            block = cells.stored(f"perf-{workload}-block-{backend}", command, mode="block", **match)
            ratio = cells.ratio(
                f"{workload}-vectorization-{backend}", command, loop, block, "loop median over block median"
            )
            rows.append([f"{sizes[workload]}, {name}", loop[1], block[1], ratio])
    return rows


def _kernel(cells: _Cells, sizes: dict[str, str]) -> list[list[str]]:
    rows = [
        [MIDRULE],
        [r"\multicolumn{7}{l}{\emph{Compiled kernel}, \texttt{pdsi()}: Python against Rust (seconds)}"],
        ["", "Python median", "Rust median", "Ratio"],
    ]
    for command, workload, mode, label in (
        ("library", "series", "loop", "loop"),
        ("library", "divisions", "loop", "loop"),
        ("library", "divisions", "block", "block"),
        ("grid", "subset", "loop", "loop"),
        ("grid", "subset", "block", "block"),
        ("grid", "grid", "block", "block"),
    ):
        match = {**LIBRARY, "workload": workload, "mode": mode}
        python = cells.stored(f"perf-{workload}-{mode}-python", command, backend="python", **match)
        rust = cells.stored(f"perf-{workload}-{mode}-rust", command, backend="rust", **match)
        ratio = cells.ratio(f"{workload}-{mode}-compiled", command, python, rust, "Python median over Rust median")
        rows.append([f"{sizes[workload]}, {label}", python[1], rust[1], ratio])
    return rows


def _others(cells: _Cells, sizes: dict[str, str]) -> list[list[str]]:
    rows = [
        [MIDRULE],
        [
            rf"\multicolumn{{7}}{{l}}{{\emph{{Other implementations}}\textsuperscript{{d}}, {sizes['divisions']}"
            r" (seconds)\textsuperscript{c}}"
        ],
        ["", "Median", "Min", "Max", "Water balance", "Recursion", "Start-up"],
    ]
    comparator = {"workload": "divisions", "index": "pdsi"}
    others = (  # label, file, row, ledger key
        (
            "Library, Python loop",
            "library",
            {**LIBRARY, **DIVISIONS, "backend": "python"},
            "divisions-loop-python",
        ),
        (
            "Library, Rust loop",
            "library",
            {**LIBRARY, **DIVISIONS, "backend": "rust"},
            "divisions-loop-rust",
        ),
        (
            r"NCEI \texttt{pdi.f}\textsuperscript{a}",
            "comparators",
            {**comparator, "implementation": "ncei-pdi.f", "mode": "program"},
            "pdi-f",
        ),
        (
            r"\texttt{JonKing93/pdsi}\textsuperscript{b}",
            "comparators",
            {**comparator, "implementation": "jonking93", "mode": "loop"},
            "jonking93",
        ),
        (
            r"\texttt{Sibada/scPDSI}",
            "comparators",
            {**comparator, "implementation": "Sibada/scPDSI", "mode": "loop"},
            "sibada",
        ),
    )
    start_up = {  # the start-up row of each ledger key and its name; the library's two rows share one; pdi.f has none
        "divisions-loop-python": ("climate_indices", "library"),
        "divisions-loop-rust": ("climate_indices", "library"),
        "jonking93": ("jonking93", "jonking93"),
        "sibada": ("Sibada/scPDSI", "sibada"),
    }
    for label, command, match, base in others:
        median = cells.stored(f"perf-{base}", command, **match)
        low = cells.stored(f"perf-{base}-min", command, field="min_s", **match)
        high = cells.stored(f"perf-{base}-max", command, field="max_s", **match)
        stages = [cells.stage(base, command, field, **match) for field in ("water_balance_s", "recursion_s")]
        if base in start_up:
            implementation, name = start_up[base]
            start = cells.stored(f"perf-startup-{name}", "comparators", implementation=implementation, mode="start-up")[
                1
            ]
        else:
            path, i, row = cells.row(command, **match)
            if "process start" not in str(row["samples"][0].get("stages")):
                raise SystemExit(f"{rel(path)} rows.{i}: the wall clock is no longer stated to include process start")
            start = NOT_SEPARABLE
        rows.append([label, median[1], low[1], high[1], *stages, start])
    return rows


def _notes(cells: _Cells, run: dict[str, Any]) -> list[list[str]]:
    """The table's own notes: the hardware record, the repetitions, the equivalence rule and four footnotes."""
    ledger, hardware = cells.ledger, run["hardware"]
    path, comparators = cells.files["comparators"][0], cells.files["comparators"][1]
    cores = {level["name"]: (i, level["physical_cores"]) for i, level in enumerate(hardware["core_levels"])}
    if not {"Super", "Efficiency"} <= cores.keys():
        raise SystemExit("the hardware record does not name its Super and Efficiency cores")
    n = {}
    for name, metric, value in (
        ("repetitions", "repetitions", run["repetitions"]),
        ("logical-cpus", "hardware.logical_cpus", hardware["logical_cpus"]),
        ("super-cores", f"hardware.core_levels.{cores['Super'][0]}.physical_cores", cores["Super"][1]),
        ("efficiency-cores", f"hardware.core_levels.{cores['Efficiency'][0]}.physical_cores", cores["Efficiency"][1]),
    ):
        n[name] = ledger.add(f"perf-{name}", value, count(value), path, metric)
    gib = hardware["memory_bytes"] / 2**30
    memory = ledger.derive("perf-memory-gib", gib, f"{gib:g}", [path], "hardware.memory_bytes divided by 2**30")
    facts = {
        name: ledger.add(f"perf-{name}", value, text, path, metric)
        for name, metric, value, text in (
            ("processor", "hardware.processor", hardware["processor"], tex(hardware["processor"])),
            ("platform", "hardware.platform", hardware["platform"], tex(hardware["platform"])),
            ("python", "hardware.python", hardware["python"], tex(hardware["python"])),
            ("numpy", "hardware.numpy", hardware["numpy"], tex(hardware["numpy"])),
            ("commit", "revision.commit", run["revision"]["commit"], run["revision"]["commit"][:8]),
            ("equivalence", "equivalence", run["equivalence"], tex(run["equivalence"])),
        )
    }
    recipes = comparators.get("recipes")
    recipe = recipes.get("pdi_f-supplied-dp") if isinstance(recipes, dict) else None
    flags = recipe.get("gfortran_flags") if isinstance(recipe, dict) else None
    if not isinstance(flags, str) or "-O0" not in flags:
        raise SystemExit("the pdi.f recipe is no longer built with -O0")
    _, _, jonking93 = cells.row("comparators", implementation="jonking93", index="pdsi", mode="loop")
    if any("amd64" not in str(sample.get("emulation")) for sample in jonking93["samples"]):
        raise SystemExit("the JonKing93 rows no longer say they ran under amd64 emulation")
    notes = (
        f"{facts['processor']} ({n['super-cores']} ``Super'' and {n['efficiency-cores']} ``Efficiency'' cores, "
        f"{n['logical-cpus']} logical CPUs, {memory} GiB), {facts['platform']}, CPython {facts['python']}, "
        f"NumPy {facts['numpy']}, commit {facts['commit']}. {n['repetitions']} repetitions per row, each run in a fresh "
        f"process, with the median shown, and the minimum and maximum for the other implementations. "
        f"Equivalence rule: {facts['equivalence']}.",
        r"\textsuperscript{a}\,\texttt{pdi.f} is built with \texttt{-O0}, and its wall clock includes process start and"
        " text input and output.",
        r"\textsuperscript{b}\,Octave ran under amd64 emulation.",
        rf"\textsuperscript{{c}}\,A cell that cannot be separated reads ``{NOT_SEPARABLE}''; none is left blank.",
        r"\textsuperscript{d}\,Implementations labelled \texttt{pdsi} differ in recursion lineage.",
    )
    return [[MIDRULE], *([rf"\multicolumn{{7}}{{p{{13.5cm}}}}{{\footnotesize {note}}}"] for note in notes)]


def render(out: Path, ledger: Ledger) -> None:
    files = {command: performance(ledger, command) for command in ("comparators", "library", "grid")}
    run = _same_run({command: doc for command, (_, doc) in files.items()})
    ledger.studies[STUDY35] = {
        "revision": run["revision"]["commit"],
        "files": [rel(path) for path, _ in files.values()],
    }
    cells = _Cells(ledger, files)
    sizes = {}
    for workload, command, mode, label in SIZES:
        path, i, row = cells.row(command, **LIBRARY, workload=workload, mode=mode, backend="python")
        n = ledger.add(f"perf-n-{workload}", row["n_series"], count(row["n_series"]), path, f"rows.{i}.n_series")
        sizes[workload] = label.format(n=n)
    body = [*_vectorization(cells, sizes), *_kernel(cells, sizes), *_others(cells, sizes), *_notes(cells, run)]
    write_table(out, "table7-performance.tex", "lrrrrrr", [], body)
