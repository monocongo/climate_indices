"""Manuscript 2, Figure 4: the share of months in which the two Palmer recursions disagree, by division.

``per_division_rate_P`` in ``palmer-recursion-divergence-results.json`` (REFIMPL-29): for each of the 344
divisions, the share of its months in which ``pdi.f`` and the Wells recursion, run on the same Z-Index with
Palmer's national duration factors, differ by more than 1e-9. The bars are ranked, with the median marked
and the lowest and highest divisions labelled. The store does not hold each division's dominant class, so the
bars carry no class colouring. The ledger also takes the other values the text will quote from the same
store: the headline and where its largest difference is, the observed value of each hypothesis, the episodes,
the category changes, and the months and episodes in each class.
"""

from __future__ import annotations

import calendar
import re
import statistics
from pathlib import Path
from typing import Any

import numpy as np
from _pipeline import (
    CATEGORICAL,
    FULL_WIDTH_IN,
    RESULTS29,
    STUDY29,
    Ledger,
    count,
    is_number,
    pct,
    save,
    sig,
    style,
)
from matplotlib.figure import Figure

DIVISIONS = 344
MONTHS = 1536  # January 1895 to December 2022, in every division
OBSERVED = {  # the observed values of each hypothesis: name in the store, ledger key, text
    "H1": (("rate", "rate", "percent4"), ("max_abs_diff", "max-abs-diff", "sig4")),
    "H2": (("residual_episodes", "residual-episodes", "count"),),
    "H3": (("floating_point_months_share", "floating-point-share", "percent"),),
    "H4": (("pdi_closer_share", "pdi-closer-share", "percent"), ("ties", "ties", "count")),
    "H5": (("disagreeing", "disagreeing", "count"), ("n", "n", "count"), ("rate", "rate", "percent3")),
}
TEXT = {
    "count": lambda x: count(x),
    "percent": lambda x: pct(x),
    "percent3": lambda x: sig(100 * x, 3),
    "percent4": lambda x: sig(100 * x, 4),
    "sig4": lambda x: sig(x, 4),
}


def _require(ok: bool, what: str) -> None:
    if not ok:
        raise SystemExit(f"{RESULTS29.name}: {what}")


def _get(node: Any, *path: str) -> Any:
    """The value at ``path`` in nested objects, or ``None`` where a step is missing or not an object."""
    for part in path:
        node = node.get(part) if isinstance(node, dict) else None
    return node


def _check(stored: Any) -> dict[str, float]:
    """The per-division rates, after checking that the store is whole and adds up to its own headline."""
    rates = _get(stored, "per_division_rate_P")
    _require(
        isinstance(rates, dict)
        and len(rates) == DIVISIONS
        and all(re.fullmatch(r"\d{4}", k) and is_number(v) and 0 <= v <= 1 for k, v in rates.items()),
        f"per_division_rate_P must hold {DIVISIONS} rates between 0 and 1, keyed by division",
    )
    disagreeing = _get(stored, "headline", "P", "disagree_counts", "1e-09")
    months = DIVISIONS * MONTHS
    _require(
        _get(stored, "months") == _get(stored, "headline", "P", "months") == months and type(disagreeing) is int,
        f"headline.P must count {months} months and the disagreeing months at 1e-09",
    )
    # Rates are stored to six places, so each one times the months of a division is that division's count.
    rate = _get(stored, "headline", "P", "disagree_rate")
    _require(
        sum(round(r * MONTHS) for r in rates.values()) == disagreeing
        and is_number(rate)
        and abs(rate - disagreeing / months) < 1e-12
        and is_number(_get(stored, "headline", "P", "max_abs_diff")),
        "the per-division rates do not add up to the headline disagreeing months",
    )
    episodes, by_months = (_get(stored, "attribution", f"{unit}_by_label") for unit in ("episodes", "months"))
    _require(
        all(isinstance(v, dict) and v and all(type(n) is int for n in v.values()) for v in (episodes, by_months))
        and episodes.keys() == by_months.keys()
        and sum(episodes.values()) == _get(stored, "episodes")
        and sum(by_months.values()) == disagreeing,
        "the episodes and months by class must cover the same classes and add up to the headline",
    )
    _require(
        type(_get(stored, "category_changes", "months")) is int
        and is_number(_get(stored, "category_changes", "share_of_disagreeing_months")),
        "category_changes must hold the months and their share",
    )
    _require(
        isinstance(_get(stored, "hypotheses"), dict)
        and stored["hypotheses"].keys() == OBSERVED.keys()
        and all(
            isinstance(_get(stored, "hypotheses", h, "pass"), bool)
            and all(is_number(_get(stored, "hypotheses", h, name)) for name, _, _ in fields)
            for h, fields in OBSERVED.items()
        ),
        "hypotheses must hold H1 to H5, each with a verdict and its observed values",
    )
    # The shares and rates are stored to six places; each must follow from the counts it is a share of.
    changed, h1, h5 = (
        _get(stored, *path) for path in (("category_changes",), ("hypotheses", "H1"), ("hypotheses", "H5"))
    )
    _require(
        disagreeing > 0
        and h5["n"] > 0
        and abs(changed["share_of_disagreeing_months"] - changed["months"] / disagreeing) < 1e-6
        and abs(h5["rate"] - h5["disagreeing"] / h5["n"]) < 1e-6
        and abs(h1["rate"] - rate) < 1e-6
        and abs(h1["max_abs_diff"] - stored["headline"]["P"]["max_abs_diff"]) < 1e-6,
        "category_changes, H5 and H1 do not follow from the headline counts",
    )
    # The text gives the division and month of the largest disagreement as an effect of the abatement offset, class A.
    size, division, year, month = (
        _get(stored, "largest_by_label", "A", name) for name in ("abs_diff", "division", "year", "month")
    )
    _require(
        is_number(size) and abs(size - stored["headline"]["P"]["max_abs_diff"]) < 1e-6,
        "the largest disagreement is not in class A",
    )
    _require(
        isinstance(division, str)
        and re.fullmatch(r"\d{4}", division) is not None
        and type(year) is int
        and type(month) is int
        and 1 <= month <= 12,
        "largest_by_label.A must hold a division, a year and a month",
    )
    commit = _get(stored, "pinned_commit")
    _require(isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit) is not None, "no pinned commit")
    return rates


def _label(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _record(ledger: Ledger, stored: dict[str, Any], rates: dict[str, float]) -> tuple[str, str, str, str, str]:
    """Add the entries; the texts of the lowest, median and highest rate and the divisions of the extremes."""

    def add(key: str, text: str, metric: str) -> str:
        node: Any = stored
        for part in metric.split("."):
            node = node[part]
        return ledger.add(f"diverge-{key}", node, text, RESULTS29, metric)

    headline = stored["headline"]["P"]
    add("months", count(headline["months"]), "headline.P.months")
    add("disagreeing", count(headline["disagree_counts"]["1e-09"]), "headline.P.disagree_counts.1e-09")
    add("rate", sig(100 * headline["disagree_rate"], 4), "headline.P.disagree_rate")
    add("max-abs-diff", sig(headline["max_abs_diff"], 4), "headline.P.max_abs_diff")
    peak = stored["largest_by_label"]["A"]
    add("max-abs-diff-division", peak["division"], "largest_by_label.A.division")
    ledger.derive(
        "diverge-max-abs-diff-month",
        f"{peak['year']}-{peak['month']:02d}",
        f"{calendar.month_name[peak['month']]} {peak['year']}",
        [RESULTS29],
        "largest_by_label.A.year and month",
    )
    for hid, fields in OBSERVED.items():
        result, h = stored["hypotheses"][hid], hid.lower()
        add(f"{h}-passed", "pass" if result["pass"] else "fail", f"hypotheses.{hid}.pass")
        for name, key, kind in fields:
            add(f"{h}-{key}", TEXT[kind](result[name]), f"hypotheses.{hid}.{name}")
    add("episodes", count(stored["episodes"]), "episodes")
    add("category-months", count(stored["category_changes"]["months"]), "category_changes.months")
    add(
        "category-share",
        pct(stored["category_changes"]["share_of_disagreeing_months"]),
        "category_changes.share_of_disagreeing_months",
    )
    of_all = stored["category_changes"]["months"] / headline["months"]
    how = "category_changes.months over headline.P.months"
    ledger.derive("diverge-category-share-of-all", of_all, pct(of_all), [RESULTS29], how)
    for name in sorted(stored["attribution"]["episodes_by_label"]):
        for unit in ("episodes", "months"):
            value = stored["attribution"][f"{unit}_by_label"][name]
            add(f"class-{_label(name)}-{unit}", count(value), f"attribution.{unit}_by_label.{name}")
    lowest, highest = min(rates, key=lambda d: (rates[d], d)), max(rates, key=lambda d: (rates[d], d))
    texts = [
        add("rate-min", pct(rates[lowest]), f"per_division_rate_P.{lowest}"),
        ledger.derive(
            "diverge-rate-median",
            statistics.median(rates.values()),
            pct(statistics.median(rates.values())),
            [RESULTS29],
            "median of the 344 per_division_rate_P values",
        ),
        add("rate-max", pct(rates[highest]), f"per_division_rate_P.{highest}"),
    ]
    for key, division, which in (("rate-min-division", lowest, "smallest"), ("rate-max-division", highest, "largest")):
        ledger.derive(
            f"diverge-{key}",
            division,
            division,
            [RESULTS29],
            f"the division with the {which} per_division_rate_P value",
        )
    return texts[0], texts[1], texts[2], lowest, highest


def render(out: Path, ledger: Ledger) -> None:
    stored = ledger.json(RESULTS29, STUDY29)
    rates = _check(stored)
    ledger.studies[STUDY29] = {
        "results": "palmer-recursion-divergence-results.json",
        "pinned_commit": stored["pinned_commit"],
    }
    low_text, median_text, high_text, lowest, highest = _record(ledger, stored, rates)
    ranked = sorted(rates.values())  # the figure draws the values, ranked; the labels name the extremes
    values = 100 * np.asarray(ranked)
    median = 100 * statistics.median(ranked)
    with style():
        fig = Figure(figsize=(FULL_WIDTH_IN, 4.8), layout="constrained")
        ax = fig.subplots()
        ax.barh(
            np.arange(1, DIVISIONS + 1),
            values,
            height=1.0,
            color=CATEGORICAL[4],
            edgecolor=CATEGORICAL[4],
            linewidth=0.2,
        )
        ax.axvline(median, color=CATEGORICAL[5], linewidth=0.8, linestyle="--")
        ax.text(median + 0.25, 0.1 * DIVISIONS, f"median {median_text}%", color=CATEGORICAL[5], fontsize=7, va="center")
        ax.text(values[0] + 0.25, 1, f"{lowest}: {low_text}%", fontsize=6.5, va="center")
        ax.text(values[-1] + 0.25, DIVISIONS, f"{highest}: {high_text}%", fontsize=6.5, va="center")
        ax.set_xlim(0, 1.18 * values[-1])
        ax.set_ylim(-5, DIVISIONS + 6)  # room for the labels at both ends
        ax.set_yticks([])
        ax.set_xlabel("Months in which the two recursions disagree (%)")
        ax.set_ylabel(f"{DIVISIONS} climate divisions, ranked by rate")
        save(fig, out, "figure4-divergence-rate.pdf")
