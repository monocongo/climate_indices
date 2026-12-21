"""Manuscript 2, Table 2: the registered hypotheses of REFIMPL-31 and their verdicts.

One row per hypothesis row of ``results/verdicts.json``. The known-beforehand column is the one
of the report's registered-results table (``palmer-comparison.md``), kept so replications are
not read as new predictions; that table's verdicts must agree with the stored ones. Rows on the
self-calibrating index are not shown, and a note under the table names their hypotheses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from _pipeline import (
    PAIRS31,
    PAIRS_M2,
    REPORT31,
    RESULTS31,
    STAGE_LABELS,
    STUDY31,
    Ledger,
    count,
    markdown_table,
    md_tex,
    pair_tex,
    sig,
    write_table,
)

REGISTERED = "| ID | Pair (package vs reference) | Stage | Criterion | Pass | Max d | Verdict | Known beforehand |"
CRITERIA = {"class": "same class", "oracle": "oracle"}


def _stage_rows(
    ledger: Ledger, source: Path, hid: str, rows: list[dict[str, Any]], verdict: str, known: str
) -> list[list[str]]:
    """The table rows of one hypothesis, one per shown stage; only the first names it and its verdict."""
    stages = [row["stage"] for row in rows]
    body: list[list[str]] = []
    for i, row in enumerate(rows):
        if row["pair"] not in PAIRS31:
            raise SystemExit(f"{hid}: unregistered pair {row['pair']!r}")
        if row["stage"] not in STAGE_LABELS or row["criterion"] not in CRITERIA:
            raise SystemExit(f"{hid}: unregistered stage or criterion: {row['stage']!r}, {row['criterion']!r}")
        if row["pair"] not in PAIRS_M2:
            continue
        key = f"{hid.lower()}-{row['stage'].replace('_', '-')}"
        if stages.count(row["stage"]) > 1:
            key += "-" + row["pair"].split(" vs ")[0].split("/")[-1]
        metric = f"hypotheses.{hid}.rows.{i}"
        passing = ledger.add(
            f"{key}-pass",
            row["divisions_passing"],
            count(row["divisions_passing"]),
            source,
            f"{metric}.divisions_passing",
        )
        max_d = ledger.add(f"{key}-max-d", row["max_d"], sig(row["max_d"], 3), source, f"{metric}.max_d")
        cells = [pair_tex(row["pair"]), STAGE_LABELS[row["stage"]], CRITERIA[row["criterion"]], passing, max_d]
        body.append(["", *cells, "", ""] if body else [hid, *cells, verdict, known])
    return body


def _report_rows(ledger: Ledger, hypotheses: dict[str, Any]) -> dict[str, list[str]]:
    """The report's registered-results rows by hypothesis; their verdicts must agree with the stored ones."""
    report = {row[0]: row for row in markdown_table(ledger.text(REPORT31, STUDY31), REGISTERED)}
    if set(report) != set(hypotheses):
        raise SystemExit(f"report rows {sorted(report)} do not match the verdicts {sorted(hypotheses)}")
    for hid, row in report.items():
        if row[6].strip("*") != ("pass" if hypotheses[hid]["passed"] else "fail"):
            raise SystemExit(f"{hid}: the report's verdict {row[6]!r} differs from verdicts.json")
    return report


def render(out: Path, ledger: Ledger) -> None:
    source = RESULTS31 / "verdicts.json"
    hypotheses = ledger.json(source, STUDY31)["hypotheses"]
    report = _report_rows(ledger=ledger, hypotheses=hypotheses)
    known = {hid: md_tex(row[7]) for hid, row in report.items()}
    body = []
    hidden: list[str] = []  # hypotheses with no shown row
    partly: list[str] = []  # hypotheses with a row that is not shown
    for hid in sorted(hypotheses):
        result, h = hypotheses[hid], hid.lower()
        verdict = "pass" if result["passed"] else r"\textbf{fail}"
        if "rows" not in result:  # H3: a rate and a maximum over all months, not a class per division
            metric = f"hypotheses.{hid}"
            share = result["share_percent"]
            ledger.add(f"{h}-share-percent", share, sig(share, 4), source, f"{metric}.share_percent")
            ledger.add(
                f"{h}-disagreeing", result["disagreeing"], count(result["disagreeing"]), source, f"{metric}.disagreeing"
            )
            ledger.add(f"{h}-months", result["months"], count(result["months"]), source, f"{metric}.months")
            max_abs = ledger.add(
                f"{h}-max-abs", result["max_abs"], sig(result["max_abs"], 5), source, f"{metric}.max_abs"
            )
            _, pair, stage, criterion, *_ = report[hid]
            body.append(
                [hid, md_tex(pair), STAGE_LABELS[stage], md_tex(criterion), "n/a", max_abs, verdict, known[hid]]
            )
            continue
        shown = _stage_rows(
            ledger=ledger, source=source, hid=hid, rows=result["rows"], verdict=verdict, known=known[hid]
        )
        if len(shown) < len(result["rows"]):
            (partly if shown else hidden).append(hid)
        body += shown
    note = (
        r"\emph{Pass}: the number of passing divisions. "
        f"Not shown: the registered hypotheses on the self-calibrating index ({', '.join(hidden)}) and the"
        rf" \texttt{{scpdsi}} rows of {' and '.join(partly)}, whose verdicts cover those rows too."
        r" The study record, \texttt{palmer-comparison.md}, reports them."
    )
    body.append([rf"\multicolumn{{8}}{{p{{14cm}}}}{{\footnotesize {note}}}"])
    head = [r"ID & Pair & Stage & Criterion & Pass & Max $d$ & Verdict & Known before \\"]
    write_table(out, "table2-hypotheses.tex", "lp{3.8cm}lp{1.8cm}rrlp{2.2cm}", head, body)
