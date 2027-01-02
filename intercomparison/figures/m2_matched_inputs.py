"""Manuscript 2: ``pdsi()`` against nClimDiv on NCEI's own inputs, and what separates the registered inputs from them.

The table goes from the inputs of the registered comparison to those that NCEI has published, one change at a time.
The text says "every division and month", so a record with an exception stops the build. Sources:
``matched.json``, ``ncei-programs.json``, ``calibration.json`` and ``posthoc-v3.4.1.json`` of
``intercomparison/studies/palmer-matched-inputs``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from _pipeline import (
    MIDRULE,
    RELEASE,
    RESULTS31,
    RESULTS_MATCHED,
    STUDY31,
    STUDY_MATCHED,
    Ledger,
    count,
    month_words,
    pct,
    rel,
    sig,
    write_table,
)

RECORD, PROGRAMS = RESULTS_MATCHED / "matched.json", RESULTS_MATCHED / "ncei-programs.json"
CALIBRATION = RESULTS_MATCHED / "calibration.json"
POSTHOC = RESULTS_MATCHED / "posthoc-v3.4.1.json"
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
FIRST_ROW, CALENDAR_ROW, FORMULA_ROW = "1998_29", "1998_28", "1998_29_formula"  # rows of posthoc-v3.4.1.json
CONSTANTS_ROWS = ("2024_29", "2024_28")
CATEGORY_EDGES = (0.5, 1.0, 2.0, 3.0, 4.0)  # the CLASS_EDGES of the study's posthoc.py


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
    nearer = record["nearer_recursion"]
    if nearer["pdi_matches"] != nearer["months"]:
        raise SystemExit("the product is no longer within 0.0051 of the pdi.f rules wherever the recursions differ")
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
    for index in INDEX_LABELS:
        found, metric = record["matched"][TO_2022][index], f"matched.{TO_2022}.{index}"
        value, largest = found["rounded_to_another_hundredth"], found["max_abs"]
        add(f"matched-rounding-{index}", f"{metric}.rounded_to_another_hundredth", *_counted(value))
        add(f"matched-to-2022-{index}-max-d-long", f"{metric}.max_abs", largest, f"{largest:.6f}")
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
    nearer = record["nearer_recursion"]
    add("matched-recursions-differ", "nearer_recursion.months", *_counted(nearer["months"]))
    add("matched-pdi-nearer", "nearer_recursion.pdi_nearer", *_counted(nearer["pdi_nearer"]))
    _published_z(ledger, record["published_z"]["pdi"])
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
        metric = metric.replace(".months", ".divisions")
        add(f"matched-extension-{index}-divisions", metric, *_counted(found["divisions"]), source=PROGRAMS)


def _published_z(ledger: Ledger, found: dict[str, Any]) -> None:
    """The months in which the product's own Z does not give its PDSI within the limit, early and late in the record."""
    every, early, metric = found["all_months"], found["before_last_24_months"], "published_z.pdi"
    within = every["within_0.025"]
    ledger.add("matched-z-pdi-within", within, count(within), RECORD, f"{metric}.all_months.within_0.025")
    outside, before = (row["months"] - row["within_0.025"] for row in (every, early))
    for key, value, how in (
        ("outside", outside, f"{metric}.all_months: months - within_0.025"),
        ("outside-before", before, f"{metric}.before_last_24_months: months - within_0.025"),
        ("outside-late", outside - before, f"{metric}: the first difference less the second"),
    ):
        ledger.derive(f"matched-z-pdi-{key}", value, count(value), [RECORD], how)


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


def _check_posthoc(ledger: Ledger, posthoc: dict[str, Any], record: dict[str, Any]) -> Mapping[str, np.ndarray]:
    """Every claim of the text on the post hoc additions that is not itself a printed number.

    Returns the months over 0.05 of every row, by division and month, with which the counts of the record agree.
    """
    if posthoc["environment"]["git_dirty"] or posthoc["inputs"] != record["inputs"]:
        raise SystemExit(f"{POSTHOC.name} has other inputs, or comes from a checkout with uncommitted files")
    if posthoc["library"]["tag"] != RELEASE:
        raise SystemExit(f"{POSTHOC.name} is not about release {RELEASE}")
    rows = posthoc["constants_and_calendar"]["rows"]
    if rows[FIRST_ROW][OVER] != record["attribution"]["paper"][OVER]:
        raise SystemExit("the first row of the post hoc table is not the registered comparison")
    marks = posthoc["constants_and_calendar"]["months_over_0.05"]
    path = RESULTS_MATCHED / marks["file"]
    months = ledger.array(path, STUDY_MATCHED)
    if ledger.sources[rel(path)]["sha256"] != marks["sha256"]:
        raise SystemExit(f"{marks['file']} is not the file that the post hoc record names")
    first = months[FIRST_ROW]
    for name, row in rows.items():
        marked = months[name]
        found = {OVER: marked.sum(), "resolved": (first & ~marked).sum(), "new": (marked & ~first).sum()}
        if any(row[key] != value for key, value in found.items()):
            raise SystemExit(f"row {name} of {POSTHOC.name} does not count the months of {marks['file']}")
    if (months[CONSTANTS_ROWS[0]] != months[CONSTANTS_ROWS[1]]).any():
        raise SystemExit("the constants no longer resolve the same months with either calendar")
    moved = np.flatnonzero((months[FIRST_ROW] != months[CALENDAR_ROW]).any(axis=0))
    if {int(month) // 12 + int(marks["first_month"][:4]) for month in moved} != {1900, 1901}:
        raise SystemExit("the calendar alone moves months outside 1900 and 1901")
    _check_late_months(posthoc["latest_months"], record)
    return months


def _check_late_months(latest: dict[str, Any], record: dict[str, Any]) -> None:
    """The late months of the post hoc record are those of matched.json, and they lie in its last two years."""
    last = record["record"]["last_month"]
    before = f"{int(last[:4]) - 2}{last[4:]}"
    for index in ("pdsi", "phdi"):
        listed = latest[index]["months"]
        over = [month for month in listed if abs(month["library"] - month["published"]) > 0.05]
        if not len(over) == len(listed) == record["matched"][WHOLE][index][OVER]:
            raise SystemExit("the post hoc record lists other late months than matched.json")
        late = record["over_published_precision"][index]
        if len({month["division"] for month in listed}) != late["divisions"]:
            raise SystemExit("the post hoc record lists other late divisions than matched.json")
        if any(not before < month["month"] <= last for month in listed):
            raise SystemExit("the post hoc record lists a month outside the last two years")
    if _late_category_changes(latest["phdi"])["same"] != len(latest["phdi"]["months"]):
        raise SystemExit("a late PHDI month changes its category")
    for index in ("pdsi", "phdi"):
        if _late_category_changes(latest[index]) != latest[index]["class_changes"]["as_computed"]:
            raise SystemExit("the category changes of the post hoc record are not those of its late months")


def _late_category_changes(latest: dict[str, Any]) -> dict[str, int]:
    """How many of the listed months are drier, wetter and the same in the library, from their values."""
    ours, published = (_category([month[name] for month in latest["months"]]) for name in ("library", "published"))
    stored = [(month["class"]["as_computed"], month["class"]["published"]) for month in latest["months"]]
    if stored != list(zip(ours.tolist(), published.tolist(), strict=True)):
        raise SystemExit("a late month has another category than its value gives")
    found = {"library_drier": ours < published, "library_wetter": ours > published, "same": ours == published}
    return {name: int(months.sum()) for name, months in found.items()}


def _category(values: list[float]) -> np.ndarray:
    """Palmer's category, negative when dry. A value on a boundary belongs to the category farther from zero."""
    return (np.sign(values) * np.digitize(np.abs(values), CATEGORY_EDGES)).astype(int)


def _posthoc(ledger: Ledger, posthoc: dict[str, Any], record: dict[str, Any], months: Mapping[str, np.ndarray]) -> None:
    """Constants and calendar one at a time, and the latest months by category."""

    def add(key: str, metric: str, value: int) -> None:
        ledger.add(f"matched-{key}", value, count(value), POSTHOC, metric)

    rows, metric = posthoc["constants_and_calendar"]["rows"], "constants_and_calendar.rows"
    alone = CONSTANTS_ROWS[0]
    for key, row in (("constants", alone), ("calendar", CALENDAR_ROW)):
        for name in ("resolved", "new"):
            add(f"{key}-{name}", f"{metric}.{row}.{name}", rows[row][name])
    share = rows[alone]["resolved"] / rows[FIRST_ROW][OVER]
    how = f"{metric}.{alone}.resolved / {metric}.{FIRST_ROW}.{OVER}"
    ledger.derive("matched-constants-resolved-share", share, pct(share), [POSTHOC], how)
    for key, row in (("calendar", CALENDAR_ROW), ("formula", FORMULA_ROW)):
        moved = rows[row]["resolved"] + rows[row]["new"]
        how = f"{metric}.{row}.resolved + {metric}.{row}.new"
        ledger.derive(f"matched-{key}-moved", moved, count(moved), [POSTHOC], how)
    # Between these two rows only the constants change: both take their PE from the formula.
    add("formula-over", f"{metric}.{FORMULA_ROW}.{OVER}", rows[FORMULA_ROW][OVER])
    resolved = int((months[FORMULA_ROW] & ~months[alone]).sum())
    source = RESULTS_MATCHED / posthoc["constants_and_calendar"]["months_over_0.05"]["file"]
    how = f"months marked in {FORMULA_ROW} and not in {alone}"
    ledger.derive("matched-constants-only-resolved", resolved, count(resolved), [source], how)
    share = resolved / rows[FORMULA_ROW][OVER]
    how += f" / {metric}.{FORMULA_ROW}.{OVER}"
    ledger.derive("matched-constants-only-resolved-share", share, pct(share), [source, POSTHOC], how)

    latest = posthoc["latest_months"]["pdsi"]
    for key, name in (("drier", "library_drier"), ("wetter", "library_wetter"), ("same", "same")):
        value = latest["class_changes"]["as_computed"][name]
        add(f"late-{key}", f"latest_months.pdsi.class_changes.as_computed.{name}", value)
    classes = [(month["class"]["as_computed"], month["class"]["published"]) for month in latest["months"]]
    opposite = sum(ours * published < 0 for ours, published in classes)
    how = "latest_months.pdsi.months with class.as_computed and class.published of opposite sign"
    ledger.derive("matched-late-opposite", opposite, count(opposite), [POSTHOC], how)
    dates = [month["month"] for month in latest["months"]]
    for key, date in (("first", min(dates)), ("last", max(dates))):
        how = f"{key} of latest_months.pdsi.months, in words"
        ledger.derive(f"matched-late-{key}", date, month_words(date), [POSTHOC], how)
    whole = record["record"]
    window = whole["division_months"] - record["matched"][RESOLVED]["pdsi"]["months"]
    if window != 24 * whole["divisions"]:
        raise SystemExit("the resolved record does not leave out 24 months of every division")
    how = f"record.division_months - matched.{RESOLVED}.pdsi.months"
    ledger.derive("matched-late-window", window, count(window), [RECORD], how)
    share = len(dates) / window
    how = f"matched.{WHOLE}.pdsi.{OVER} / (record.division_months - matched.{RESOLVED}.pdsi.months)"
    ledger.derive("matched-late-share", share, pct(share), [RECORD], how)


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
    last_month = month_words(record["record"]["last_month"])
    _numbers(ledger, record, programs, last_month)
    _calibration(ledger, ledger.json(CALIBRATION, STUDY_MATCHED), record["inputs"])
    posthoc = ledger.json(POSTHOC, STUDY_MATCHED)
    _posthoc(ledger, posthoc, record, _check_posthoc(ledger, posthoc, record))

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
