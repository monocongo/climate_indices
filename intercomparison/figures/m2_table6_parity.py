"""Manuscript 2, platform table: the Rust and Python ``pdsi()`` paths on the five release targets (REFIMPL-34).

One row per target, with macOS arm64 as the reference: the largest Rust-Python difference over the four
index arrays (the largest relative difference in brackets), the fitted parameters' largest difference,
the sign, NaN and infinity mismatches, and the outputs whose SHA-256 differs from the reference report's
for the same division, for the Rust path and for the Python path, with the divisions they fall in. Only the
``pdsi`` block of each division is read, because manuscript 2 reports the standard family. Sources: the five
``parity-<target>.json.gz`` reports of run 46069019548. Magnitudes of the differences between targets come
from local reproductions that are not stored, so the table leaves them out.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from _pipeline import RESULTS34, STUDY34, Ledger, count, is_number, sig, write_table

TARGETS = (  # report name, row label, ledger key; the first is the reference
    ("aarch64-apple-darwin", "macOS arm64", "macos-arm64"),
    ("aarch64-unknown-linux-gnu", "Linux aarch64", "linux-aarch64"),
    ("x86_64-unknown-linux-gnu", "Linux x86-64", "linux-x86-64"),
    ("x86_64-apple-darwin", "macOS x86-64", "macos-x86-64"),
    ("x86_64-pc-windows-msvc", "Windows x86-64", "windows-x86-64"),
)
TOOLCHAIN = {  # report name: the machine and the operating system its toolchain record must name
    "aarch64-apple-darwin": ("arm64", "macOS"),
    "aarch64-unknown-linux-gnu": ("aarch64", "Linux"),
    "x86_64-unknown-linux-gnu": ("x86_64", "Linux"),
    "x86_64-apple-darwin": ("x86_64", "macOS"),
    "x86_64-pc-windows-msvc": ("AMD64", "Windows"),
}
INDEX_ARRAYS = ("pdsi", "phdi", "pmdi", "zindex")
OUTPUTS = (*INDEX_ARRAYS, "params")
SIDES = ("rust", "python")
MISMATCHES = ("sign", "nan", "infinite")
DIVISIONS = 344
LISTED = 3  # a cell names the divisions when there are this many or fewer


def _path(target: str) -> Path:
    return RESULTS34 / f"parity-{target}.json.gz"


def _require(ok: bool, target: str, what: str) -> None:
    if not ok:
        raise SystemExit(f"{_path(target).name}: {what}")


def _block(target: str, division: str, record: Any) -> dict[str, Any]:
    """The ``pdsi`` block of one division, once its outputs are shown to carry digests and non-negative difference measures."""
    block = record.get("pdsi") if isinstance(record, dict) else None
    _require(isinstance(block, dict) and block.keys() >= set(OUTPUTS), target, f"division {division} has no pdsi block")
    for name in OUTPUTS:
        output = block[name] if isinstance(block[name], dict) else {}
        digests = [output.get(f"{side}_sha256") for side in SIDES]
        fields = ["max_abs"] if name == "params" else ["max_abs", "max_rel", *(f"{m}_mismatches" for m in MISMATCHES)]
        _require(
            all(isinstance(d, str) and re.fullmatch(r"[0-9a-f]{64}", d) for d in digests)
            and all(is_number(output.get(f)) and output[f] >= 0 for f in fields),
            target,
            f"division {division} {name} lacks digests or non-negative difference measures",
        )
    return block


def _check(target: str, report: Any) -> dict[str, dict[str, Any]]:
    """The ``pdsi`` block of each division, once the report's own summary is shown to follow from them."""
    divisions = report.get("divisions") if isinstance(report, dict) else None
    _require(
        isinstance(divisions, dict)
        and len(divisions) == DIVISIONS == report.get("divisions_count")
        and all(re.fullmatch(r"\d{4}", division) for division in divisions),
        target,
        f"must hold {DIVISIONS} divisions, each keyed by four digits",
    )
    toolchain = report.get("toolchain")
    machine, system = TOOLCHAIN[target]
    _require(
        isinstance(toolchain, dict)
        and toolchain.get("machine") == machine
        and str(toolchain.get("platform")).startswith(system),
        target,
        f"the toolchain record does not name a {system} {machine} machine",
    )
    blocks = {division: _block(target, division, record) for division, record in divisions.items()}
    summary = report.get("summary")
    for name in OUTPUTS:
        stored = summary.get(f"pdsi.{name}") if isinstance(summary, dict) else None
        _require(isinstance(stored, dict), target, f"summary has no pdsi.{name}")
        follows = stored.get("max_abs") == max(b[name]["max_abs"] for b in blocks.values())
        if name != "params":
            follows = (
                follows
                and stored.get("max_rel") == max(b[name]["max_rel"] for b in blocks.values())
                and all(
                    stored.get(f"{m}_mismatches") == sum(b[name][f"{m}_mismatches"] for b in blocks.values())
                    for m in MISMATCHES
                )
            )
        _require(follows, target, f"summary pdsi.{name} does not follow from the divisions")
    return blocks


def _differing(blocks: dict[str, dict[str, Any]], reference: dict[str, dict[str, Any]], side: str) -> dict[str, int]:
    """Per division, the outputs whose digest differs from the reference report's; divisions with none are left out."""
    key = f"{side}_sha256"
    where = {d: sum(b[o][key] != reference[d][o][key] for o in OUTPUTS) for d, b in blocks.items()}
    return {division: n for division, n in where.items() if n}


def _row(
    ledger: Ledger, target: str, label: str, slug: str, report: dict[str, Any], differing: dict[str, str]
) -> list[str]:
    """The cells of one target; ``differing`` is what its digests differ in from the reference, per side."""
    path, summary, key = _path(target), report["summary"], f"parity-{slug}"
    arrays = ", ".join(f"pdsi.{name}" for name in INDEX_ARRAYS)
    max_abs = max(summary[f"pdsi.{name}"]["max_abs"] for name in INDEX_ARRAYS)
    max_rel = max(summary[f"pdsi.{name}"]["max_rel"] for name in INDEX_ARRAYS)
    params = summary["pdsi.params"]["max_abs"]
    cells = [
        label,
        ledger.derive(f"{key}-max-abs", max_abs, sig(max_abs, 3), [path], f"largest max_abs of the summaries {arrays}")
        + " ("
        + ledger.derive(
            f"{key}-max-rel", max_rel, sig(max_rel, 3), [path], f"largest max_rel of the summaries {arrays}"
        )
        + ")",
        ledger.derive(f"{key}-params-max-abs", params, sig(params, 3), [path], "max_abs of the summary pdsi.params"),
    ]
    mismatches = []
    for kind, name in zip(MISMATCHES, ("sign", "nan", "inf"), strict=True):
        total = sum(summary[f"pdsi.{array}"][f"{kind}_mismatches"] for array in INDEX_ARRAYS)
        how = f"sum of {kind}_mismatches over the summaries {arrays}"
        mismatches.append(ledger.derive(f"{key}-{name}", total, count(total), [path], how))
    cells.append(" / ".join(mismatches))
    return cells + [differing[side] for side in SIDES]


def _differences(
    ledger: Ledger, target: str, slug: str, blocks: dict[str, dict[str, Any]], reference: dict[str, dict[str, Any]]
) -> dict[str, str]:
    """The cell of each side: the outputs whose digest differs from the reference report's, and where."""
    sources = [_path(target), _path(TARGETS[0][0])]
    cells = {}
    for side in SIDES:
        where = {
            d: n
            for d, b in blocks.items()
            if (n := sum(b[o][f"{side}_sha256"] != reference[d][o][f"{side}_sha256"] for o in OUTPUTS))
        }
        ids, key = sorted(where), f"parity-{slug}-{side}"
        what = (
            f"{side}_sha256 digests of the pdsi block that differ from the reference report's, per division and output"
        )
        outputs = ledger.derive(f"{key}-outputs", sum(where.values()), count(sum(where.values())), sources, what)
        kind = f"divisions in which a {side}_sha256 digest differs from the reference report's"
        noun = "division" if len(ids) == 1 else "divisions"
        place = ledger.derive(f"{key}-divisions", len(ids), f"{count(len(ids))} {noun}", sources, f"number of {kind}")
        if 0 < len(ids) <= LISTED:
            place = ledger.derive(f"{key}-division-ids", ids, ", ".join(ids), sources, f"the {kind}")
        cells[side] = f"{outputs} in {place}" if ids else outputs
    return cells


def render(out: Path, ledger: Ledger) -> None:
    reports = {target: ledger.json(_path(target), STUDY34) for target, _, _ in TARGETS}
    blocks = {target: _check(target, report) for target, report in reports.items()}
    if len({frozenset(b) for b in blocks.values()}) != 1:
        raise SystemExit("the five parity reports do not cover the same divisions")
    reference = TARGETS[0][0]
    ledger.studies[STUDY34] = {"reference": reference, "targets": [target for target, _, _ in TARGETS]}
    outputs = DIVISIONS * len(OUTPUTS)
    ledger.add("parity-divisions", DIVISIONS, count(DIVISIONS), _path(reference), "divisions_count")
    how = "the divisions times the five outputs of the pdsi block"
    ledger.derive("parity-outputs", outputs, count(outputs), [_path(reference)], how)
    body = []
    for target, label, slug in TARGETS:
        if target == reference:
            differing = dict.fromkeys(SIDES, "reference")
        else:
            differing = _differences(ledger, target, slug, blocks[target], blocks[reference])
        body.append(_row(ledger, target, label, slug, reports[target], differing))
    columns = (
        "Rust vs Python, max abs (max rel)",
        "Parameters, max abs",
        r"Sign, NaN, $\infty$ mismatches",
        "Rust outputs differing from macOS arm64",
        "Python outputs differing from macOS arm64",
    )
    # a ragged-right header in a narrow column; the braces end the \raggedright before the cell ends
    head = [" & ".join(["Target", *(r"{\raggedright " + column + r"\par}" for column in columns)]) + r" \\"]
    note = (
        rf"\texttt{{pdsi()}} only. Counts are out of {count(outputs)} outputs ({DIVISIONS} divisions times PDSI, PHDI, PMDI,"
        " Z-Index and the fitted parameters), compared by the SHA-256 of their float64 bytes. A cell names the divisions when"
        f" there are {LISTED} or fewer. The size of the differences between targets was measured in local reproductions that"
        " are not stored."
    )
    body.append([rf"\multicolumn{{6}}{{p{{12.5cm}}}}{{\footnotesize {note}}}"])
    write_table(out, "table6-parity.tex", "lp{2.4cm}p{1.9cm}p{1.8cm}p{3.2cm}p{3.2cm}", head, body)
