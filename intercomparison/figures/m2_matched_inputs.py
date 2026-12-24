"""Manuscript 2: ``pdsi()`` against nClimDiv on NCEI's own inputs, and what separates the registered inputs from them.

The table goes from the inputs of the registered comparison to those that NCEI has published, one change at a time.
The text says "every division and month", so a record with an exception stops the build. Sources:
``matched.json``, ``ncei-programs.json`` and ``calibration.json`` of ``intercomparison/studies/palmer-matched-inputs``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from _pipeline import (
    MIDRULE,
    RESULTS31,
    RESULTS_MATCHED,
    STUDY31,
    STUDY_MATCHED,
    Ledger,
    count,
    pct,
    rel,
    sig,
    write_table,
)

RECORD, PROGRAMS = RESULTS_MATCHED / "matched.json", RESULTS_MATCHED / "ncei-programs.json"
CALIBRATION = RESULTS_MATCHED / "calibration.json"
INDEX_LABELS = {"pdsi": "PDSI", "phdi": "PHDI", "pmdi": "PMDI", "z": "Z-Index"}
TO_2022, WHOLE, RESOLVED = "1895-2022", "whole_record", "without_last_24_months"
MONTHS_TO_2022 = 1536  # January 1895 to December 2022, the MONTHS of study.py
OVER_PUBLISHED, OVER = "over_0.0051", "over_0.05"  # counts of months in the matched record
# each row adds one change to the row above it
STEPS = {
    "paper": "1998 constants, record to December 2022 (registered)",
    "constants": "2024 constants",
    "constants_and_revisions": "and the 2026 temperature and precipitation",
    "constants_and_revisions_to_2023": "and the record to December 2023",
    "constants_revisions_and_length": "and the record to {last_month}",
}
MONTHS = "January February March April May June July August September October November December".split()


def _check(record: dict[str, Any], programs: dict[str, Any], registered: dict[str, Any]) -> None:
    """Every claim of the text that is not itself a printed number."""
    if record["environment"]["git_dirty"] or programs["environment"]["git_dirty"]:
        raise SystemExit("a matched-input record was written from a checkout with uncommitted files")
    if record["inputs"] != programs["inputs"]:
        raise SystemExit("the matched-input records were made from other inputs")
    whole = record["record"]
    expected = {TO_2022: whole["divisions"] * MONTHS_TO_2022, WHOLE: whole["division_months"]}
    if any(record["matched"][p][index]["months"] != n for p, n in expected.items() for index in INDEX_LABELS):
        raise SystemExit("an index of the matched record does not cover every division and month")
    if any(record["matched"][TO_2022][index][OVER_PUBLISHED] for index in INDEX_LABELS):
        raise SystemExit("the library no longer matches nClimDiv within 0.0051 in every month to 2022")
    if any(record["matched"][RESOLVED][index][OVER_PUBLISHED] for index in INDEX_LABELS):
        raise SystemExit("a difference from nClimDiv lies before the last 24 months")
    if any(record["matched"][WHOLE][index][OVER_PUBLISHED] for index in ("pmdi", "z")):
        raise SystemExit("PMDI or Z-Index differs from nClimDiv in the last 24 months")
    first = record["attribution"]["paper"]
    if (first["median_division_mae"], first["max_abs"]) != (
        round(registered["median_mae"], 6),
        round(registered["max_d"], 6),
    ):
        raise SystemExit("the first line of the attribution is not the registered comparison")
    if record["attribution"]["constants_and_revisions_to_2024"][OVER]:
        raise SystemExit("a record to December 2024 no longer removes every difference")
    v2 = programs["pdi_v2"]["against_product_over_0.01"]
    if {index: row["months"] for index, row in v2.items()} != dict.fromkeys(INDEX_LABELS, whole["division_months"]):
        raise SystemExit("the run of pdi_v2.f90 does not cover every index, division and month")
    if any(row["over"] for row in v2.values()):
        raise SystemExit("pdi_v2.f90 no longer gives the product within 0.01 in every month")


def _numbers(ledger: Ledger, record: dict[str, Any], programs: dict[str, Any], last_month: str) -> None:
    def add(key: str, metric: str, value: Any, text: str, source: Path = RECORD) -> None:
        ledger.add(key, value, text, source, metric)

    first, constants = record["attribution"]["paper"], record["attribution"]["constants"]
    add("nclimdiv-pooled-median", "attribution.paper.median_abs", first["median_abs"], sig(first["median_abs"], 3))
    add("nclimdiv-within-share", "attribution.paper.within_0.05", first["within_0.05"], pct(first["within_0.05"]))
    share = 1 - constants[OVER] / first[OVER]
    how = "1 - attribution.constants.over_0.05 / attribution.paper.over_0.05"
    ledger.derive("matched-constants-share", share, pct(share), [RECORD], how)

    months = record["matched"][TO_2022]["pdsi"]["months"]
    add("matched-months", f"matched.{TO_2022}.pdsi.months", months, count(months))
    value = record["matched"][TO_2022]["pdsi"]["rounded_to_another_hundredth"]
    add("matched-rounding-pdsi", f"matched.{TO_2022}.pdsi.rounded_to_another_hundredth", *_counted(value))
    months = record["matched"][WHOLE]["pdsi"]["months"]
    add("matched-record-months", f"matched.{WHOLE}.pdsi.months", months, count(months))
    ledger.derive(
        "matched-last-month", record["record"]["last_month"], last_month, [RECORD], "record.last_month, in words"
    )
    late = record["over_published_precision"]
    for index in ("pdsi", "phdi"):
        add(f"matched-late-{index}", f"over_published_precision.{index}.months", *_counted(late[index]["months"]))
    add("matched-late-pdsi-divisions", "over_published_precision.pdsi.divisions", *_counted(late["pdsi"]["divisions"]))
    largest = record["matched"][WHOLE]["pdsi"]["max_abs"]
    add("matched-late-pdsi-max", f"matched.{WHOLE}.pdsi.max_abs", largest, f"{largest:.1f}")

    for rules in ("pdi", "wells"):
        value = record["published_z"][rules]["all_months"]["share"]
        add(f"matched-z-{rules}-share", f"published_z.{rules}.all_months.share", value, pct(value))
    for key, name in (("months", "months"), ("zero", "zero_matches"), ("updated", "updated_matches")):
        add(f"matched-x2-{key}", f"x2_at_establishment.{name}", *_counted(record["x2_at_establishment"][name]))
    value = record["nearer_recursion"]["pdi_nearer_share"]
    add("matched-pdi-nearer-share", "nearer_recursion.pdi_nearer_share", value, pct(value))
    metric = "pdi_f.published.pdsi_1895-2022_where_the_processes_differ"
    found = programs["pdi_f"]["published"]["pdsi_1895-2022_where_the_processes_differ"]
    add("matched-isolation-months", f"{metric}.months", *_counted(found["months"]), source=PROGRAMS)
    for run in ("per_division", "one_process"):
        value = found[f"{run}_share"]
        add(f"matched-isolation-{run.replace('_', '-')}", f"{metric}.{run}_share", value, pct(value), source=PROGRAMS)
    for index, found in programs["pdi_v2"]["record_cut_in_2022_then_extended"].items():
        if found["returned_to_the_library"] != found["months"]:
            raise SystemExit(f"{index}: the longer record no longer gives the library's value in every month")
        metric = f"pdi_v2.record_cut_in_2022_then_extended.{index}.months"
        add(f"matched-extension-{index}", metric, *_counted(found["months"]), source=PROGRAMS)


def _calibration(ledger: Ledger, record: dict[str, Any], inputs: dict[str, Any]) -> None:
    """The run that changes only the calibration period, against the grid of Section 8."""
    if record["environment"]["git_dirty"] or record["inputs"] != inputs:
        raise SystemExit("calibration.json has other inputs, or comes from a checkout with uncommitted files")
    found = record["mean_difference_against_grid"]
    if found["pearson_r"] < 0.99 or abs(found["slope_of_grid_on_calibration"] - 1) > 0.02:
        raise SystemExit("the calibration period alone no longer gives the grid's mean differences")
    for key, name, text in (
        ("r", "pearson_r", "{:.3f}"),
        ("slope", "slope_of_grid_on_calibration", "{:.2f}"),
        ("grid-mean", "median_abs_grid", "{:.2f}"),
        ("left", "median_abs_grid_minus_calibration", "{:.2f}"),
    ):
        path = f"mean_difference_against_grid.{name}"
        ledger.add(f"calibration-only-{key}", found[name], text.format(found[name]), CALIBRATION, path)
    middle = record["summary_across_divisions"]["median_abs_difference"]["median"]
    path = "summary_across_divisions.median_abs_difference.median"
    ledger.add("calibration-only-median-abs", middle, f"{middle:.1f}", CALIBRATION, path)


def _counted(value: int) -> tuple[int, str]:
    return value, count(value)


def render(out: Path, ledger: Ledger) -> None:
    record, programs = ledger.json(RECORD, STUDY_MATCHED), ledger.json(PROGRAMS, STUDY_MATCHED)
    registered = ledger.json(RESULTS31 / "exploratory.json", STUDY31)["library-python/pdsi vs nclimdiv"]["pdsi"]
    _check(record, programs, registered)
    ledger.studies[STUDY_MATCHED] = {
        "record": rel(RECORD),
        "record_sha256": ledger.sources[rel(RECORD)]["sha256"],
        "harness_commit": record["environment"]["git_commit"],
    }
    year, month = record["record"]["last_month"].split("-")
    last_month = f"{MONTHS[int(month) - 1]} {year}"
    _numbers(ledger, record, programs, last_month)
    _calibration(ledger, ledger.json(CALIBRATION, STUDY_MATCHED), record["inputs"])

    def row(label: str, key: str, metric: str, values: dict[str, Any]) -> list[str]:
        return [
            label,
            ledger.add(f"{key}-over", values[OVER], count(values[OVER]), RECORD, f"{metric}.{OVER}"),
            ledger.add(f"{key}-over-one", values["over_1"], count(values["over_1"]), RECORD, f"{metric}.over_1"),
            ledger.add(f"{key}-max-d", values["max_abs"], sig(values["max_abs"], 3), RECORD, f"{metric}.max_abs"),
            ledger.add(
                f"{key}-mae",
                values["median_division_mae"],
                sig(values["median_division_mae"], 2),
                RECORD,
                f"{metric}.median_division_mae",
            ),
        ]

    def heading(text: str) -> list[str]:
        return [rf"\multicolumn{{5}}{{l}}{{\emph{{{text}}}}}"]

    body = [heading("PDSI, 1895--2022, as the inputs change")]
    body += [
        row(label.format(last_month=last_month), f"matched-{name.replace('_', '-')}", f"attribution.{name}", values)
        for name, label in STEPS.items()
        for values in (record["attribution"][name],)
    ]
    for title, period in (
        ("NCEI's inputs, 1895--2022", TO_2022),
        (f"NCEI's inputs, January 1895 to {last_month}", WHOLE),
    ):
        body += [[MIDRULE], heading(title)]
        key = "to-2022" if period == TO_2022 else "whole"
        body += [
            row(label, f"matched-{key}-{index}", f"matched.{period}.{index}", record["matched"][period][index])
            for index, label in INDEX_LABELS.items()
        ]
    head = [r"Inputs or index & Months over 0.05 & Over 1 & Max $d$ & Median MAE \\"]
    write_table(out, "table-nclimdiv-inputs.tex", "p{7.4cm}rrrr", head, body)
