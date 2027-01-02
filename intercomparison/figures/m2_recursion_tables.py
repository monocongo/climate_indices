"""Manuscript 2, tables of the recursion section: categories, episodes and single rules (issue 2104).

``table-recursion-categories.tex`` counts the months by Palmer category under each set of rules,
``table-recursion-episodes.tex`` puts every episode under the rules that are necessary in it, and
``table-recursion-rules.tex`` sets "only this rule" beside "all but this rule". The module also records what the
section quotes of division 0501's trace and the bounds that follow from the recurrence. Sources:
``palmer-recursion-divergence-results.json`` and ``categories.json``. Runs after the modules that read those stores
first, because most of the cells are their ledger entries.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from _pipeline import (
    RESULTS29,
    RESULTS_CATEGORIES,
    ROOT,
    STUDY29,
    STUDY_CATEGORIES,
    Ledger,
    count,
    month_words,
    sig,
    write_table,
)

RECORD = RESULTS_CATEGORIES / "categories.json"
REPORT = ROOT / "docs/research/reference-papers/palmer-recursion-divergence.md"
CLASSES = (
    "extreme drought",
    "severe drought",
    "moderate drought",
    "mild drought",
    "incipient drought",
    "near normal",
    "incipient wet spell",
    "slightly wet",
    "moderately wet",
    "very wet",
    "extremely wet",
)
BOUNDS = (r"$\le-4$", "$-3$", "$-2$", "$-1$", "$-0.5$", "normal", "$0.5$", "$1$", "$2$", "$3$", r"$\ge4$")
DROUGHT_CLASSES = {"-2": 3, "-3": 2, "-4": 1}  # how many of CLASSES lie at or below each limit
RULES = {"E": "Establishment", "A": "Abatement offset", "C": "Candidate carried", "T": "Termination"}
NEITHER = "overdetermined:E+A"  # no rule is necessary, and E or A alone removes the episode
OFFSETS = {"pdi": 0.15, "wells": 0.1545}  # what each set of rules subtracts from Z while a wet spell may end
DISAGREE = 1e-6  # the series are stored to six places
STATE = ("x1", "x2", "x3")


def _check_matrix(record: dict[str, Any], stored: dict[str, Any]) -> np.ndarray:
    """The matrix, after checking that it gives the counts of the text and that no value lies on a boundary."""
    found = record["category_matrix"]
    matrix = np.asarray(found["months"])
    if tuple(found["classes"]) != CLASSES or matrix.shape != (len(CLASSES), len(CLASSES)):
        raise SystemExit("the category matrix does not hold Palmer's eleven categories")
    if found["values_on_a_boundary"]:
        raise SystemExit("a PDSI value lies on a category boundary, so the boundary rule changes a count")
    if (matrix.sum(), matrix.sum() - np.trace(matrix)) != (stored["months"], stored["category_changes"]["months"]):
        raise SystemExit("the category matrix does not add up to the months and changes of the study")
    for limit, n in DROUGHT_CLASSES.items():
        row = stored["post_hoc"]["drought_classes"][limit]
        if (matrix[:n].sum(), matrix[:n, n:].sum(), matrix[n:, :n].sum()) != (
            row["months"],
            row["leave"],
            row["enter"],
        ):
            raise SystemExit(f"the category matrix does not give the months at or below {limit}")
    return matrix


def _categories(out: Path, ledger: Ledger, matrix: np.ndarray) -> None:
    def cell(i: int, j: int) -> str:
        key = f"categories-from-{CLASSES[i].replace(' ', '-')}-to-{CLASSES[j].replace(' ', '-')}"
        value = int(matrix[i, j])
        return ledger.add(key, value, count(value), RECORD, f"category_matrix.months.{i}.{j}")

    places = range(len(CLASSES))
    body = [[CLASSES[i].capitalize(), *(cell(i, j) for j in places)] for i in places]
    head = [
        rf"\texttt{{pdi.f}} rules & \multicolumn{{{len(CLASSES)}}}{{c}}{{Wells rules}} \\",
        rf"\cmidrule(lr){{2-{len(CLASSES) + 1}}}",
        " & ".join(["", *BOUNDS]) + r" \\",
    ]
    write_table(out, "table-recursion-categories.tex", "l" + "r" * len(CLASSES), head, body)


def _episodes(out: Path, ledger: Ledger, stored: dict[str, Any]) -> None:
    """One row for every observed set of necessary rules, and the sums over the sets that hold C or T."""
    episodes, months = (stored["attribution"][f"{unit}_by_label"] for unit in ("episodes", "months"))
    if any("T" in label.split("+") and "E" not in label.split("+") for label in episodes):
        raise SystemExit("an episode needs T without E")
    labels = sorted((label for label in episodes if label != NEITHER), key=lambda label: -episodes[label])
    if any(not set(label.split("+")) <= set(RULES) for label in labels):
        raise SystemExit("an episode has a label other than the four rules")
    body = []
    for label in [*labels, NEITHER]:
        key = "diverge-class-" + re.sub(r"[^a-z]+", "-", label.lower())
        name = "None (changing E or A is enough)" if label == NEITHER else label.replace("+", " + ")
        body.append([name, *(ledger.entries[f"{key}-{unit}"]["text"] for unit in ("episodes", "months"))])
    body.append(["All", *(ledger.entries[key]["text"] for key in ("diverge-episodes", "diverge-disagreeing"))])
    write_table(out, "table-recursion-episodes.tex", "lrr", [r"Necessary rules & Episodes & Months \\"], body)

    for rule, key, units in (("C", "c", ("episodes", "months")), ("T", "t", ("months",))):
        holding = [label for label in labels if rule in label.split("+")]
        for unit in units:
            total = sum(stored["attribution"][f"{unit}_by_label"][label] for label in holding)
            how = f"sum of attribution.{unit}_by_label over {', '.join(sorted(holding))}"
            ledger.derive(f"diverge-with-{key}-{unit}", total, count(total), [RESULTS29], how)
    others = stored["months"] - stored["post_hoc"]["drought_classes"]["-2"]["months"]
    how = "months - post_hoc.drought_classes.-2.months"
    ledger.derive("diverge-drought-2-others", others, count(others), [RESULTS29], how)
    alone = stored["post_hoc"]["h5"]["threshold_alone"]
    ledger.add("diverge-h5-threshold-alone", alone, count(alone), RESULTS29, "post_hoc.h5.threshold_alone")
    if sum(months.values()) != stored["headline"]["P"]["disagree_counts"]["1e-09"]:
        raise SystemExit("the months of the episodes do not add up")


def _rules(out: Path, ledger: Ledger, record: dict[str, Any]) -> None:
    rules = record["single_rules"]["rules"]
    same = {"episodes_removed": 0, "months_left": _months(ledger), "months_new": 0}
    for rule, name in (("Tol", "the tolerances"), ("T", "the termination rule")):
        if rules[rule]["only_this_changed"] != same:
            raise SystemExit(f"{name} alone changes which months differ")
    if any(rules["Tol"]["all_but_this_changed"].values()):
        raise SystemExit("an episode needs the tolerances")
    body = []
    for rule, label in (*RULES.items(), ("Tol", "Tolerances")):
        key, cells = rule.lower(), []
        for change, short, episodes in (
            ("only_this_changed", "only", "removed"),
            ("all_but_this_changed", "all-but", "remaining"),
        ):
            cells.append(ledger.entries[f"categories-{key}-episodes-{episodes}"]["text"])
            for field in ("months_left", "months_new"):
                value = rules[rule][change][field]
                metric = f"single_rules.rules.{rule}.{change}.{field}"
                name = f"categories-{key}-{short}-{field.replace('_', '-')}"
                cells.append(ledger.add(name, value, count(value), RECORD, metric))
        body.append([label if rule == "Tol" else f"{label} ({rule})", *cells])
    head = [
        r" & \multicolumn{3}{c}{Only this rule changed} & \multicolumn{3}{c}{All but this rule changed} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r" & Episodes & Months & Of these & Episodes & Months & Of these \\",
        r"Rule & removed & left & new & remaining & left & new \\",
    ]
    write_table(out, "table-recursion-rules.tex", "lrrrrrr", head, body)


def _months(ledger: Ledger) -> int:
    return int(ledger.entries["diverge-disagreeing"]["value"])


def _signed(value: float, places: int) -> str:
    """A number with a typographic minus."""
    return f"{value:.{places}f}".replace("-", r"\ensuremath{-}")


def _check_ends(series: dict[str, Any], rows: dict[str, Any], peak: dict[str, Any]) -> None:
    """Stop unless the trace runs from one shared state to the next and opens with the largest difference."""
    names, first = list(rows), series["first_different_state"]
    for name in (series["last_same_state"], series["same_state_again"]):
        if any(rows[name]["pdi"][field] != rows[name]["wells"][field] for field in (*STATE, "end_probability")):
            raise SystemExit(f"the two states are not the same in {name}")
    if names[0] != series["last_same_state"]:
        raise SystemExit("the trace does not start in the last month with the same state")
    if not first == series["largest_difference"] == series["pdsi_differs"][0] == names[1]:
        raise SystemExit("the largest difference is not in the first month in which the states differ")
    if (series["division"], first) != (peak["division"], f"{peak['year']}-{peak['month']:02d}"):
        raise SystemExit("the trace is not of the largest difference, which the text puts under the abatement offset")
    if series["first_different_fields"] != ["end_probability"]:
        raise SystemExit("the states first differ in more than the end probability")
    if [rows[first][side]["category"] for side in OFFSETS] != [5, 0]:
        raise SystemExit("the largest difference is not between extremely wet and near normal")


def _decision(series: dict[str, Any], rows: dict[str, Any]) -> tuple[str, dict[str, np.ndarray]]:
    """The month in which the decisions part, and the sums of Z less the offset that explain it."""
    names = list(rows)
    decision = next(name for name, row in rows.items() if any(row["pdi"][x] != row["wells"][x] for x in STATE))
    differ = [name for name, row in rows.items() if abs(row["pdi"]["pdsi"] - row["wells"]["pdsi"]) > DISAGREE]
    span = names[1 : names.index(decision) + 1]
    if not (differ == span and series["pdsi_differs"][1] == decision):
        raise SystemExit("the PDSI does not differ in every month from the first to the decision")
    parted, last = rows[decision], rows[series["same_state_again"]]
    if parted["pdi"]["end_probability"] != 0 or parted["wells"]["end_probability"] <= 0:
        raise SystemExit("the month of the decision does not cancel the end under the pdi.f rules alone")
    if {last[side]["end_probability"] for side in OFFSETS} != {100.0}:
        raise SystemExit("the spell does not end in the month in which the states agree again")
    # The sum resets when it reaches zero, so up to the decision it is the plain sum of Z less the offset.
    sums = {side: np.cumsum([rows[name]["z"] - offset for name in span]) for side, offset in OFFSETS.items()}
    if not (sums["pdi"][:-1].max() < 0 < sums["pdi"][-1] and sums["wells"].max() < 0):
        raise SystemExit("the sums of Z less the offset do not explain the decision")
    return decision, sums


def _case(ledger: Ledger, record: dict[str, Any], stored: dict[str, Any]) -> None:
    """Division 0501: the states before the two decisions part, the month in which they part, and why."""
    series = record["traces"]["0501"]
    rows = {row["month"]: row for row in series["months"]}
    _check_ends(series, rows, stored["largest_by_label"]["A"])
    decision, sums = _decision(series, rows)
    names, first = list(rows), series["first_different_state"]

    def derive(key: str, value: Any, text: str, how: str) -> None:
        ledger.derive(f"categories-0501-{key}", value, text, [RECORD], how)

    last_same = names[names.index(decision) - 1]
    for key, name, how in (
        ("last-same-state", series["last_same_state"], "traces.0501.last_same_state, in words"),
        ("last-same-candidates", last_same, "the month before the first in which x1, x2 or x3 differ, in words"),
        ("decision", decision, "the first month of traces.0501.months in which x1, x2 or x3 differ, in words"),
    ):
        derive(key, name, month_words(name), how)
    before = names.index(last_same)
    for index, short, fields in ((0, "start", ("x3",)), (before, "before", STATE)):
        for field in fields:
            value = rows[names[index]]["pdi"][field]
            metric = f"traces.0501.months.{index}.pdi.{field}"
            ledger.add(f"categories-0501-{short}-{field}", value, _signed(value, 3), RECORD, metric)
    for side in OFFSETS:
        value = rows[last_same][side]["end_probability"]
        metric = f"traces.0501.months.{before}.{side}.end_probability"
        ledger.add(f"categories-0501-before-{side}-probability", value, f"{value:.1f}", RECORD, metric)
    span = names.index(decision)  # the PDSI differs in each month after the first, up to the decision
    derive("months", span, count(span), "months of traces.0501 in which the PDSI differs")
    for side in OFFSETS:
        for field, key in (("end_probability", "probability"), ("pdsi", "pdsi")):
            value = rows[first][side][field]
            name = f"categories-0501-{side}-{key}"
            metric = f"traces.0501.months.1.{side}.{field}"
            ledger.add(name, value, _signed(value, 3), RECORD, metric)
        value = float(sums[side][-1])
        how = f"sum of traces.0501.months z less {OFFSETS[side]}, from the first different state to the decision"
        derive(f"{side}-sum", value, _signed(value, 2), how)


def _bounds(ledger: Ledger) -> None:
    """What the recurrence X = f X + Z/3 gives: the half-life of a gap, and the effect of a Z rounded to 0.01."""
    match = re.search(r"such a gap shrinks only by the factor (0\.\d+) a month", ledger.text(REPORT, STUDY29))
    if not match:
        raise SystemExit(f"{REPORT.name} does not give the factor by which a gap shrinks")
    factor = float(match[1])
    half_life = math.log(0.5) / math.log(factor)
    step = 0.005 / 3
    limit = step / (1 - factor)
    for key, value, text, how in (
        ("half-life", half_life, sig(half_life, 2), f"ln(1/2) / ln({factor}), in months"),
        ("rounding-step", step, sig(step, 2), "0.005 / 3, the rounding of Z in one month of X"),
        ("rounding-limit", limit, sig(limit, 2), f"0.005 / 3 / (1 - {factor}), its sum over any number of months"),
        ("rounding-total", limit + 0.005, sig(limit + 0.005, 2), "that sum and the 0.005 of a rounded PDSI"),
    ):
        ledger.derive(f"recursion-{key}", value, text, [REPORT], how)


def render(out: Path, ledger: Ledger) -> None:
    record, stored = ledger.json(RECORD, STUDY_CATEGORIES), ledger.json(RESULTS29, STUDY29)
    _categories(out, ledger, _check_matrix(record, stored))
    _episodes(out, ledger, stored)
    _rules(out, ledger, record)
    _case(ledger, record, stored)
    _bounds(ledger)
