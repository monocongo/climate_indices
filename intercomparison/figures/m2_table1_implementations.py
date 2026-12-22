"""Manuscript 2, Table 1: the implementations and configurations of the REFIMPL-31 runs.

The rows are the pre-registration's table, checked against the provenance each run recorded
in ``results/inputs.json``: every recorded upstream pin must appear in its run's row. The rows
of the self-calibrating index are checked and not shown.
"""

from __future__ import annotations

import re
from pathlib import Path

from _pipeline import (
    HEX,
    PREREG31,
    RESULTS31,
    SELF_CALIBRATING,
    STUDY31,
    Ledger,
    count,
    markdown_table,
    md_tex,
    tex,
    write_table,
)

HEADER = "| Run | Implementation and pin | Configuration | Rung |"
PINS = ("upstream_commit", "image", "pdi_f_sha256", "soilcnst_sha256")


def _run(cell: str) -> str:
    """The run a pre-registration row names: ``library-python`` from "`library-python/pdsi`, `/scpdsi`"."""
    match = re.match(r"`([^`/]+)", cell)
    if match is None:
        raise SystemExit(f"no run name in {cell!r}")
    return match.group(1)


def render(out: Path, ledger: Ledger) -> None:
    rows = markdown_table(ledger.text(PREREG31, STUDY31), HEADER)
    source = RESULTS31 / "inputs.json"
    inputs = ledger.json(source, STUDY31)
    registered: dict[str, str] = {}
    previous = ""
    for row in rows:
        # A row that says "the same ..." shares the pins of the row above it.
        previous = " ".join(([previous] if row[1].startswith("the same") else []) + row)
        registered[_run(row[0])] = previous
    for run, provenance in inputs["runs"].items():
        if run not in registered:
            raise SystemExit(f"run {run} is in inputs.json but not in the pre-registration table")
        for pin in PINS:
            if pin in provenance and provenance[pin] not in registered[run]:
                raise SystemExit(
                    f"run {run} recorded {pin} {provenance[pin]}, which its pre-registration row does not list"
                )
    commits = {provenance["git_commit"] for provenance in inputs["runs"].values()}
    if len(commits) != 1:
        raise SystemExit(f"the runs come from more than one commit: {sorted(commits)}")
    run_commit = commits.pop()
    pin = ledger.json(RESULTS31 / "verdicts.json", STUDY31)["preregistration"]
    if not HEX.fullmatch(run_commit) or not HEX.fullmatch(pin["commit"]):
        raise SystemExit("invalid run or pre-registration commit")
    commit = run_commit[:8]
    first, last = inputs["calibration_years"]
    note = (
        f"{ledger.add('divisions', len(inputs['divisions']), count(len(inputs['divisions'])), source, 'divisions')}"
        f" divisions; Calibration Period"
        f" {ledger.add('calibration-start', first, str(first), source, 'calibration_years.0')}--"
        f"{ledger.add('calibration-end', last, str(last), source, 'calibration_years.1')};"
        rf" every run from commit \texttt{{{commit}}}, a descendant of the tagged commit"
        rf" \texttt{{{pin['commit'][:8]}}} (\texttt{{{tex(pin['tag'])}}}), on {tex(inputs['compare']['platform'])}."
    )
    # The pre-registration row says "at the tagged commit"; the runs used a later one, so name it.
    body = [
        [
            md_tex(re.sub(r",\s*`/scpdsi`$", "", run)),
            md_tex(pin.replace("at the tagged commit", f"at commit `{commit}`")).replace("@", r"@\allowbreak{}"),
            md_tex(configuration).replace("/", r"/\allowbreak{}"),
            md_tex(rung),
        ]
        for run, pin, configuration, rung in rows
        if _run(run) not in SELF_CALIBRATING
    ]
    body.append([rf"\multicolumn{{4}}{{p{{14cm}}}}{{\footnotesize {note}}}"])
    head = [r"Run & Implementation and pin & Configuration & Rung \\"]
    write_table(out, "table1-implementations.tex", "p{3.6cm}p{5cm}p{4.6cm}l", head, body)
