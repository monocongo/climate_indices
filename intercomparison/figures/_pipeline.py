"""Shared code of the manuscript figure and table pipeline (REFIMPL-40, issue 1642).

Figures and tables read committed result stores only; nothing here computes an index. Every
number a table shows is also a ledger entry, so manuscript text can quote it as
``\\ledger{key}`` (``numbers.tex``) and ``check_numbers.py`` can hold the text to the ledger.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import re
import statistics
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[2]
STUDIES = ROOT / "intercomparison/studies"
STUDY31 = "refimpl-31-palmer"
RESULTS31 = STUDIES / STUDY31 / "results"
PREREG31 = ROOT / "docs/research/reference-papers/palmer-comparison-prereg.md"
REPORT31 = ROOT / "docs/research/reference-papers/palmer-comparison.md"
STUDY29 = "refimpl-29-divergence"
RESULTS29 = ROOT / "docs/research/reference-papers/palmer-recursion-divergence-results.json"
STUDY34 = "refimpl-34-parity"
RESULTS34 = ROOT / "intercomparison/studies/refimpl-34-parity/results"
STUDY35 = "refimpl-35-performance"
RESULTS35 = ROOT / "benchmarks/results"
# The committed stores, R21 to R23 in reproducibility.md. A rerun without --out writes a new timestamped
# file next to these; the pipeline never reads it, so a rerun cannot change or block the manuscript.
STORES35 = {
    "comparators": "palmer_performance_comparators_20261205T230113Z.json",
    "library": "palmer_performance_library_20261205T231309Z.json",
    "grid": "palmer_performance_grid_20261205T232246Z.json",
}

# REFIMPL-37, the gridded CONUS Palmer demonstration: its committed records, and the nClimDiv fixture the
# divisional comparison read. The 7.4 GiB grid is not committed; the maps come from a small extract of it.
STUDY37 = "refimpl-37-gridded-palmer"
DIR37 = ROOT / "docs/research/reference-papers"
MANIFEST37 = DIR37 / "gridded-palmer-conus-manifest-a2.json"
MANIFEST37_FIRST, MANIFEST37_SECOND = (
    DIR37 / "gridded-palmer-conus-manifest.json",
    DIR37 / "gridded-palmer-conus-manifest-run2.json",
)
DIVISIONS37 = DIR37 / "gridded-palmer-conus-divisions.json"
PARITY37 = DIR37 / "gridded-palmer-conus-parity.json"
MAPS37 = DIR37 / "gridded-palmer-conus-maps.npz"
NCLIMDIV = ROOT / "tests/fixture/nclimdiv"
STUDY_MATCHED = "palmer-matched-inputs"
RESULTS_MATCHED = STUDIES / STUDY_MATCHED / "results"
STUDY_JONKING93 = "palmer-jonking93-variants"
RESULTS_JONKING93 = STUDIES / STUDY_JONKING93 / "results"
STUDY_CATEGORIES = "palmer-recursion-categories"
RESULTS_CATEGORIES = STUDIES / STUDY_CATEGORIES / "results"
NCLIMDIV_START_YEAR = 1895  # the fixtures run from January 1895
MAP_LATITUDE = 38.0  # near the middle of CONUS; the map's x axis is scaled by its cosine

# Pairs of the REFIMPL-31 comparison, in the order the tables and figures show them: library
# backends, the pdsi() lineage, the scpdsi() lineage, then every pair against nClimDiv.
PAIRS31 = (
    "library-native/pdsi vs library-python/pdsi",
    "library-native/scpdsi vs library-python/scpdsi",
    "library-python/pdsi vs pdi_f-supplied-dp",
    "library-python/pdsi vs pdi_f-supplied-sp",
    "library-python/pdsi vs pdi_f-published",
    "library-python/pdsi vs jonking93",
    "library-python/scpdsi vs wells-oracle",
    "library-python/scpdsi vs ktripa",
    "ktripa vs wells-oracle",
    "library-python/pdsi vs nclimdiv",
    "pdi_f-supplied-dp vs nclimdiv",
    "pdi_f-published vs nclimdiv",
    "jonking93 vs nclimdiv",
    "library-python/scpdsi vs nclimdiv",
    "ktripa vs nclimdiv",
)
# Manuscript 2 reports the standard family only (maintainer, 2026-12-18; "Paper B first" in map
# issue 1602). The registered runs and pairs on the self-calibrating index stay in the stores
# and in palmer-comparison.md.
SELF_CALIBRATING = ("scpdsi", "ktripa", "wells-oracle")
PAIRS_M2 = tuple(pair for pair in PAIRS31 if not any(name in pair for name in SELF_CALIBRATING))

# Stages in the registered attribution order (palmer-comparison-prereg.md, "Class edges and
# stages"); the labels are valid in both matplotlib mathtext and LaTeX.
STAGE_LABELS = {
    "pr": "PR",
    "pro": "PRO",
    "pl": "PL",
    "r": "R",
    "tl": "TL",
    "et": "ET",
    "ro": "RO",
    "alpha": r"$\alpha$",
    "beta": r"$\beta$",
    "gamma": r"$\gamma$",
    "delta": r"$\delta$",
    "trat": "$T$",
    "d": "$d$",
    "kprime": "$K'$",
    "k": "$K$",
    "z": "$Z$",
    "dur": "dur",
    "z_final": "$Z$ (final)",
    "pdsi": "PDSI",
    "phdi": "PHDI",
    "pmdi": "PMDI",
}

# Okabe and Ito's colour-blind-safe palette without its yellow, which is too pale for lines.
CATEGORICAL = ("#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7")
SEQUENTIAL = "viridis"
# ponytail: one draft width for every figure. GMD states only a minimum of 8 cm
# (https://www.geoscientific-model-development.net/submission.html) and the AMS figure guide
# refuses scripted reads; set per-venue widths once #1812 picks the venue.
FULL_WIDTH_IN = 16 / 2.54
RC = {
    "font.family": "DejaVu Sans",  # ships with matplotlib, so every platform embeds the same font
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
    "lines.linewidth": 1.0,
    "pdf.fonttype": 42,
    "pdf.compression": 0,  # zlib builds differ (zlib-ng, Apple zlib); uncompressed streams do not
    "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
}

MIDRULE = r"\midrule"
RELEASE = "v3.4.1"  # the library release that the manuscript reports
MONTHS = "January February March April May June July August September October November December".split()
HEX = re.compile(r"\b[0-9a-f]{40,64}\b")
KEY = re.compile(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?")
TEX = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "<": r"\textless{}",
        ">": r"\textgreater{}",
        "…": r"\ldots{}",
    }
)


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


class Ledger:
    """The sources read and the numbers taken from them, written as ``numbers.json`` and ``numbers.tex``."""

    def __init__(self) -> None:
        self.sources: dict[str, dict[str, Any]] = {}
        self.studies: dict[str, dict[str, Any]] = {}
        self.entries: dict[str, dict[str, Any]] = {}
        self._parsed: dict[str, Any] = {}

    def _read(self, path: Path, study: str) -> bytes:
        raw = path.read_bytes()
        data = gzip.decompress(raw) if path.suffix == ".gz" else raw
        self.sources[rel(path)] = {"sha256": hashlib.sha256(data).hexdigest(), "study": study}
        return data

    def json(self, path: Path, study: str) -> Any:
        """The parsed document; the harness commit it records, if any, is kept with its checksum."""
        key = rel(path)
        if key not in self._parsed:
            doc = self._parsed[key] = json.loads(self._read(path, study))
            if isinstance(doc, dict) and (
                commit := doc.get("harness_commit") or doc.get("harness", {}).get("git_commit")
            ):
                self.sources[key]["harness_commit"] = commit
        return self._parsed[key]

    def text(self, path: Path, study: str) -> str:
        return self._read(path, study).decode("utf-8")

    def array(self, path: Path, study: str) -> Any:
        """The array of a ``.npy`` file, or the arrays of a ``.npz`` file, parsed from the bytes that are hashed."""
        key = rel(path)
        if key not in self._parsed:
            self._parsed[key] = np.load(io.BytesIO(self._read(path, study)), allow_pickle=False)
        return self._parsed[key]

    def _cite(self, key: str, paths: Sequence[Path]) -> tuple[list[str], str]:
        """The names and the one study of ``paths``, after checking that ``key`` is new and every path was read."""
        if not KEY.fullmatch(key):
            raise SystemExit(f"ledger key {key!r} is not lower-case letters, digits, '.' and '-'")
        if key in self.entries:
            raise SystemExit(f"duplicate ledger key {key!r}")
        names = [rel(path) for path in paths]
        for name in names:
            if name not in self.sources:
                raise SystemExit(f"ledger key {key!r} cites {name}, which was not read")
        studies = {self.sources[name]["study"] for name in names}
        if len(studies) != 1:
            raise SystemExit(f"ledger key {key!r} cites {len(studies)} studies; it must cite sources of one")
        return names, studies.pop()

    def add(self, key: str, value: Any, text: str, source: Path, metric: str) -> str:
        """Record ``value`` as printed (``text``) under ``key`` and return ``text`` for the table cell.

        ``metric`` is the dotted path of the stored value, or of the container whose length it is.
        """
        (name,), study = self._cite(key, [source])
        self.entries[key] = {"value": value, "text": text, "study": study, "source": name, "metric": metric}
        return text

    def derive(self, key: str, value: Any, text: str, sources: Sequence[Path], how: str) -> str:
        """Record a value computed from stored ones, as ``add`` does for a stored value.

        ``how`` says what was computed, so a reader can redo it from ``sources`` (each must have been read).
        """
        names, study = self._cite(key, sources)
        self.entries[key] = {"value": value, "text": text, "study": study, "sources": names, "derived": how}
        return text

    def write(self, out: Path) -> None:
        doc = {
            "generated_by": "intercomparison/figures/make.py",
            "sha256": "of the bytes read; for a .gz file, of its decompressed bytes",
            "studies": self.studies,
            "sources": self.sources,
            "entries": self.entries,
        }
        _write(out / "numbers.json", json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        lines = [
            "% Generated by intercomparison/figures/make.py; do not edit. Sources and checksums: numbers.json.",
            "% \\ledger{key} prints a ledger value; an unknown key stops the LaTeX run.",
            r"\providecommand{\ledger}[1]{\ifcsname ledger@#1\endcsname\csname ledger@#1\endcsname"
            r"\else\errmessage{Unknown ledger key: #1}\fi}",
        ]
        lines += [
            rf"\expandafter\def\csname ledger@{k}\endcsname{{{e['text']}}}" for k, e in sorted(self.entries.items())
        ]
        _write(out / "numbers.tex", "\n".join(lines) + "\n")


def study31(ledger: Ledger) -> None:
    """Record the REFIMPL-31 manifest, after checking that the metrics document cites the committed one."""
    manifest = RESULTS31 / "inputs.json"
    ledger.json(manifest, STUDY31)
    metrics = ledger.json(RESULTS31 / "metrics.json.gz", STUDY31)
    digest = ledger.sources[rel(manifest)]["sha256"]
    if metrics["manifest_sha256"] != digest:
        raise SystemExit("metrics.json.gz does not cite the committed inputs.json")
    ledger.studies[STUDY31] = {
        "manifest": rel(manifest),
        "manifest_sha256": digest,
        "harness_commit": metrics["harness"]["git_commit"],
        "preregistration": metrics["preregistration"],
        "protocol_version": metrics["protocol_version"],
    }


def study37(ledger: Ledger) -> None:
    """Record the registered REFIMPL-37 run, after checking that its divisional record and map extract cite its manifest and one set of division polygons."""
    manifest = ledger.json(MANIFEST37, STUDY37)
    digest = ledger.sources[rel(MANIFEST37)]["sha256"]
    maps = ledger.array(MAPS37, STUDY37)
    divisions = ledger.json(DIVISIONS37, STUDY37)
    if divisions["run_manifest_sha256"] != digest or str(maps["run_manifest_sha256"]) != digest:
        raise SystemExit("the divisional record and the map extract do not both cite the committed manifest")
    if str(maps["shapefile_sha256"]) != divisions["shapefile"]["sha256"]:
        raise SystemExit("the map extract and the divisional record were not made from the same division polygons")
    ledger.studies[STUDY37] = {
        "manifest": rel(MANIFEST37),
        "manifest_sha256": digest,
        "harness_commit": manifest["software"]["git_commit"],
        "preregistration": "prereg/1639-1",
        "protocol_version": "1.1.0",
    }


def rebuilt(record: dict[str, Any], name: str) -> dict[str, Any]:
    """The ``arrays`` block of a post hoc record on the rebuilt v3.4.1 arrays, after checking what the text says of it."""
    arrays = record["arrays"]
    if record["environment"]["git_dirty"] or not record["post_hoc"]:
        raise SystemExit(f"{name} is not a post hoc record from a clean checkout")
    if arrays["stored_digest_reproduced"] or not arrays["platform"].startswith("Linux"):
        raise SystemExit(f"{name}: the text says that the arrays were rebuilt on Linux with another digest")
    if arrays["library"]["tag"] != RELEASE:
        raise SystemExit(f"{name} is not about release {RELEASE}")
    return arrays


def month_words(month: str) -> str:
    """``1896-12`` as ``December 1896``."""
    year, number = month.split("-")
    return f"{MONTHS[int(number) - 1]} {year}"


def paint_divisions(maps: Any, values: np.ndarray) -> np.ndarray:
    """One value per division, in the extract's ``codes`` order, as a grid: each cell takes its division's value."""
    division = maps["division"]
    return np.where(division >= 0, values[np.maximum(division, 0)], np.nan).astype(np.float32)


def draw_map(ax: Axes, maps: Any, grid: np.ndarray, **options: Any) -> Any:
    """``grid`` on the extract's cells as an equirectangular map, its x axis scaled by cos(:data:`MAP_LATITUDE`).

    The extract stores latitude north to south, as nClimGrid does. Returns the image, for a colour bar.
    """
    lat, lon = maps["lat"].astype(np.float64), maps["lon"].astype(np.float64)
    if not (lat[0] > lat[-1] and lon[0] < lon[-1]):
        raise SystemExit("the map extract is not stored north to south and west to east")
    half_y, half_x = (lat[0] - lat[1]) / 2, (lon[1] - lon[0]) / 2
    return ax.imshow(
        grid,
        extent=(lon[0] - half_x, lon[-1] + half_x, lat[-1] - half_y, lat[0] + half_y),
        aspect=1 / np.cos(np.radians(MAP_LATITUDE)),
        interpolation="nearest",
        **options,
    )


def performance(ledger: Ledger, command: str) -> tuple[Path, dict[str, Any]]:
    """The committed ``palmer_performance_<command>`` store named in ``STORES35``, read through ``ledger``."""
    path = RESULTS35 / STORES35[command]
    if not path.is_file():
        raise SystemExit(f"missing the committed palmer_performance_{command} store: {path}")
    doc = ledger.json(path, STUDY35)
    if (
        not isinstance(doc, dict)
        or doc.get("command") != command
        or not isinstance(doc.get("rows"), list)
        or not all(isinstance(row, dict) for row in doc["rows"])
        or type(doc.get("repetitions")) is not int
        or doc["repetitions"] < 1
    ):
        raise SystemExit(f"{rel(path)} is not a complete {command} result")
    return path, doc


def performance_row(doc: dict[str, Any], **match: Any) -> tuple[int, dict[str, Any]]:
    """The position and body of the one row whose fields equal ``match``, once its summary is checked.

    The summary must exist and be the median, minimum and maximum of the samples' wall clock, one
    sample per stored repetition, each a positive finite number of seconds: a row without one, or
    with one that does not follow from its samples, is refused rather than drawn.
    """
    hits = [(i, row) for i, row in enumerate(doc["rows"]) if all(row.get(k) == v for k, v in match.items())]
    if len(hits) != 1:
        raise SystemExit(f"{doc['command']}: expected one row matching {match}, found {len(hits)}")
    i, row = hits[0]
    summary, samples = row.get("summary"), row.get("samples")
    walls = (
        [sample.get("wall_s") if isinstance(sample, dict) else None for sample in samples]
        if isinstance(samples, list)
        else []
    )
    if (
        not isinstance(summary, dict)
        or len(walls) != doc["repetitions"]
        or not all(is_number(wall) and wall > 0 for wall in walls)
        or (summary.get("median_s"), summary.get("min_s"), summary.get("max_s"))
        != (statistics.median(walls), min(walls), max(walls))
    ):
        raise SystemExit(
            f"{doc['command']} rows.{i} {match}: no summary that follows from its {doc['repetitions']} samples"
        )
    return i, row


def sig(x: float, digits: int) -> str:
    """``x`` to ``digits`` significant figures; scientific notation below 0.001 or from 100,000.

    Scientific notation is wrapped in ``\\ensuremath``, so ``\\ledger{key}`` works in text and in math.
    """
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.{digits - 1}e}".split("e")
    power = int(exponent)
    if -3 <= power < 5:
        places = digits - 1 - power
        return f"{round(x, places):.{max(places, 0)}f}"
    return rf"\ensuremath{{{mantissa}\times10^{{{power}}}}}"


def pct(share: float) -> str:
    """A share as a percentage: one decimal from 1 %, two significant figures below."""
    value = 100 * share
    if value == 0:
        return "0"
    return f"{value:.1f}" if value >= 1 else sig(value, 2)


def is_number(x: Any) -> bool:
    """A finite JSON number: an ``int`` or ``float``, not a ``bool`` and not ``NaN`` or an infinity."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def count(n: int) -> str:
    return f"{n:,}"


def slug(pair: str) -> str:
    return pair.replace(" vs ", "--").replace("/", "-").replace("_", "-").lower()


def tex(text: str) -> str:
    return text.translate(TEX)


def pair_tex(pair: str) -> str:
    return " vs ".join(rf"\texttt{{{tex(side)}}}" for side in pair.split(" vs "))


def md_tex(cell: str) -> str:
    """A Markdown table cell as LaTeX: code spans in typewriter, hashes shortened to eight digits."""
    parts = HEX.sub(lambda m: m.group(0)[:8] + "…", cell).split("`")
    return "".join(rf"\texttt{{{tex(p)}}}" if i % 2 else tex(p) for i, p in enumerate(parts))


def markdown_table(text: str, header: str) -> list[list[str]]:
    """The body rows of the Markdown table whose header line is ``header``."""
    lines = text.splitlines()
    if header not in lines:
        raise SystemExit(f"table {header!r} not found")
    rows = []
    for line in lines[lines.index(header) + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def write_table(out: Path, name: str, colspec: str, head: list[str], rows: list[list[str]]) -> None:
    """A booktabs ``tabular`` fragment for ``\\input``; ``head`` lines are written as given, then a rule.

    A row that is ``[MIDRULE]`` writes a rule and no cells; with no ``head`` the rows follow the top rule.
    """
    body = [row[0] if row == [MIDRULE] else " & ".join(row) + r" \\" for row in rows]
    lines = [
        f"% Generated by intercomparison/figures/make.py ({name}); do not edit.",
        "% Needs \\usepackage{booktabs}. Sources and checksums: ../numbers.json.",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        *head,
        *([r"\midrule"] if head else []),
        *body,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    _write(out / "tables" / name, "\n".join(lines) + "\n")


@contextmanager
def style() -> Iterator[None]:
    """Matplotlib's built-in defaults plus ``RC``, ignoring any local matplotlibrc."""
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(RC)
        yield


def save(fig: Figure, out: Path, name: str) -> None:
    """Write ``fig`` as a PDF without timestamps or version strings, so a rerun gives the same bytes."""
    path = out / "figures" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata=dict.fromkeys(("Creator", "Producer", "CreationDate", "ModDate")))
