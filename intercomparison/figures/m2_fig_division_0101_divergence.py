"""Manuscript 2, annotated example of the recursion divergence: division 0101, January 1919 to October 1920 (REFIMPL-29, issue 1949).

Figure specification 2 of ``palmer-recursion-divergence.md``. Panel (a) is the Z-Index, the input that both recursions
share; panel (b) is the PDSI under the ``pdi.f`` and the Wells rules. E marks each month in which the Wells rules alone
establish a spell, with an X3 between 0.5 and 1 in magnitude, and a dotted line marks the month in which the two PDSI
series are equal again. Source: ``categories.json`` of ``intercomparison/studies/palmer-recursion-categories``, a run on
v3.4.1. This module also records the post hoc numbers of that study that the text may quote.
"""

from __future__ import annotations

import calendar
import re
from pathlib import Path
from typing import Any

import numpy as np
from _pipeline import (
    CATEGORICAL,
    FULL_WIDTH_IN,
    RESULTS_CATEGORIES,
    STUDY_CATEGORIES,
    Ledger,
    count,
    pct,
    rel,
    save,
    sig,
    style,
)
from matplotlib.figure import Figure

RECORD = RESULTS_CATEGORIES / "categories.json"
MONTHS = 22
DISAGREE = 1e-6  # the series are stored to six places
ESTABLISHED = {"1919-01": -0.618, "1919-03": 0.704}  # X3 under the Wells rules; issue 1949 gives the second
RULES = {"E": "e", "A": "a", "C": "c", "T": "t", "Tol": "tol"}


def _check(record: dict[str, Any]) -> dict[str, Any]:
    """The division's series, after checking that its marks follow from its months."""
    if record["harness"]["git_dirty"]:
        raise SystemExit("categories.json was written from a checkout with uncommitted files")
    series = record["traces"]["0101"]
    months = {row["month"]: row for row in series["months"]}
    if len(months) != MONTHS or [row["index"] for row in series["months"]] != list(range(288, 288 + MONTHS)):
        raise SystemExit("categories.json does not hold division 0101's months 288 to 309")
    if {name: round(months[name]["wells"]["x3"], 3) for name in series["wells_alone_establishes"]} != ESTABLISHED:
        raise SystemExit("the months that only the Wells rules establish are not those of the report")
    states = {row["month"]: row for row in (series["month_before"], *series["months"])}
    if series["month_before"]["index"] != 287:
        raise SystemExit("categories.json does not hold the month before division 0101's series")
    order = list(states)
    for name in ESTABLISHED:
        before, now = (states[key]["wells"]["x3"] for key in (order[order.index(name) - 1], name))
        # a new spell has another sign than the X3 of the month before, which is zero when no spell was established
        if states[name]["pdi"]["x3"] != 0 or np.sign(now) == np.sign(before):
            raise SystemExit(f"{name} is not a month in which the Wells rules alone establish a new spell")
    differ = [name for name, row in months.items() if abs(row["pdi"]["pdsi"] - row["wells"]["pdsi"]) > DISAGREE]
    names = list(months)
    first, again = names.index(series["first_different_pdsi"]), names.index(series["same_pdsi_again"])
    if differ != names[first:again]:
        raise SystemExit("the months in which the two series differ are not those between the stored marks")
    return series


def _month(name: str) -> str:
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", name, re.ASCII):  # the text goes into a LaTeX definition
        raise SystemExit(f"categories.json has {name!r} where a month is expected")
    year, month = name.split("-")
    return f"{calendar.month_name[int(month)]} {year}"


def _record(ledger: Ledger, record: dict[str, Any]) -> None:
    def add(key: str, text: str, *path: str) -> None:
        node: Any = record
        for part in path:
            node = node[part]
        ledger.add(f"categories-{key}", node, text, RECORD, ".".join(path))

    for limit, key in (("0.005", "over-0.005"), ("0.05", "over-0.05")):
        add(key, count(record["over"][limit]), "over", limit)
    established = record["category_changes"]["established"]
    add("established-changed", count(established["changed"]), "category_changes", "established", "changed")
    add("established-share", pct(established["share"]), "category_changes", "established", "share")
    shares = {d: row["share"] for d, row in record["category_changes"]["by_division"].items()}
    middle = float(np.median(list(shares.values())))
    how = "of the 344 category_changes.by_division shares"
    ledger.derive("categories-share-median", middle, pct(middle), [RECORD], f"median {how}")
    for name, pick in (("min", min), ("max", max)):
        division = pick(shares, key=lambda d: (shares[d], d))
        add(f"share-{name}", pct(shares[division]), "category_changes", "by_division", division, "share")
        ledger.derive(
            f"categories-share-{name}-division", division, division, [RECORD], f"division of the {name} {how}"
        )
    matrix = np.asarray(record["category_matrix"]["months"])
    rows, columns = np.indices(matrix.shape)
    far = int(matrix[abs(rows - columns) > 1].sum())
    how = "sum of category_matrix.months more than one class off the diagonal"
    ledger.derive("categories-over-one-class", far, count(far), [RECORD], how)
    for rule, key in RULES.items():
        for change, field, name in (
            ("only_this_changed", "episodes_removed", "removed"),
            ("all_but_this_changed", "episodes_remaining", "remaining"),
        ):
            value = record["single_rules"]["rules"][rule][change][field]
            add(f"{key}-episodes-{name}", count(value), "single_rules", "rules", rule, change, field)
    for division, name in (
        ("0501", "first_different_state"),
        ("0501", "same_state_again"),
        ("0101", "first_different_pdsi"),
        ("0101", "same_pdsi_again"),
    ):
        add(f"{division}-{name.replace('_', '-')}", _month(record["traces"][division][name]), "traces", division, name)


def render(out: Path, ledger: Ledger) -> None:
    record = ledger.json(RECORD, STUDY_CATEGORIES)
    series = _check(record)
    ledger.studies[STUDY_CATEGORIES] = {
        "record": rel(RECORD),
        "record_sha256": ledger.sources[rel(RECORD)]["sha256"],
        "harness_commit": record["harness"]["git_commit"],
    }
    _record(ledger, record)
    rows = series["months"]
    names = [row["month"] for row in rows]
    x = np.arange(MONTHS)
    for name in series["wells_alone_establishes"]:
        t = names.index(name)
        value = rows[t]["wells"]["x3"]
        text = sig(value, 3).replace("-", r"\ensuremath{-}")
        ledger.add(f"categories-0101-x3-{name}", value, text, RECORD, f"traces.0101.months.{t}.wells.x3")
    pdi, wells = (np.array([row[side]["pdsi"] for row in rows]) for side in ("pdi", "wells"))
    again = names.index(series["same_pdsi_again"])
    with style():
        fig = Figure(figsize=(FULL_WIDTH_IN, 3.9), layout="constrained")
        top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=(1, 1.7))
        top.bar(x, [row["z"] for row in rows], width=0.7, color="0.55")
        top.set_ylabel("Z-Index")
        top.set_title("(a)", loc="left")
        bottom.plot(x, pdi, "-o", color=CATEGORICAL[4], markersize=3.5, label="pdi.f rules")
        bottom.plot(x, wells, "--s", color=CATEGORICAL[5], markersize=3, markerfacecolor="white", label="Wells rules")
        bottom.set_ylabel("PDSI")
        bottom.set_title("(b)", loc="left")
        bottom.set_ylim(-2.2, 4.4)
        for name in series["wells_alone_establishes"]:
            t = names.index(name)
            up = rows[t]["wells"]["x3"] > 0
            bottom.annotate(
                "E",
                (t, wells[t]),
                xytext=(0, 16 if up else -16),
                textcoords="offset points",
                ha="center",
                va="center",
                fontweight="bold",
                arrowprops={"arrowstyle": "-", "linewidth": 0.6, "shrinkB": 3},
            )
        bottom.axvline(again, color="0.4", linewidth=0.8, linestyle=":")
        bottom.text(again - 0.2, -1.75, "PDSI equal again", ha="right", va="center", fontsize=7)
        for ax in (top, bottom):
            ax.axhline(0, color="0.3", linewidth=0.6)
        ticks = np.arange(0, MONTHS, 3)
        bottom.set_xticks(ticks, [f"{calendar.month_abbr[int(names[t][5:])]}\n{names[t][:4]}" for t in ticks])
        bottom.set_xlim(-0.7, MONTHS - 0.3)
        bottom.legend(loc="upper left", frameon=False)
        save(fig, out, "figure-division-0101-divergence.pdf")
