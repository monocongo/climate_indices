"""Manuscript 2, Figure 4: the share of months in which the two Palmer recursions disagree, by division.

``per_division_rate_P`` in ``palmer-recursion-divergence-results.json`` (REFIMPL-29): for each of the 344
divisions, the share of its months in which ``pdi.f`` and the Wells recursion, run on the same Z-Index with
Palmer's national duration factors, differ by more than 1e-9. The bars are ranked, with the median marked
and the lowest and highest divisions labelled. The store does not hold each division's dominant class, so the
bars carry no class colouring. The ledger also takes the other values the text will quote from the same
store: the headline and where its largest difference is, the observed value of each hypothesis, the episodes,
the category changes, the months and episodes in each class, and the post hoc block (deviation D5): the
months that leave a drought class, and where the failed hypothesis H5 comes from.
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
DROUGHT_CLASSES = ("-2", "-3", "-4")
H5_CAUSES = {"x3_already_differed": "carried", "threshold_alone": "threshold-alone"}  # name in the store, ledger key
H5_SIZES = {"0.25": "over-quarter", "0.5": "over-half"}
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


def _check_post_hoc(stored: Any, h5: dict[str, Any]) -> None:
    """The post hoc block: whole, and on the same months as hypothesis H5."""
    drought, found = (_get(stored, "post_hoc", part) for part in ("drought_classes", "h5"))
    _require(
        isinstance(drought, dict)
        and list(drought) == list(DROUGHT_CLASSES)
        and all(type(_get(row, name)) is int for row in drought.values() for name in ("months", "leave", "enter"))
        and all(0 <= row["leave"] <= row["months"] for row in drought.values()),
        "post_hoc.drought_classes must count the months in, leaving and entering -2, -3 and -4",
    )
    _require(
        isinstance(found, dict)
        and (found.get("months"), found.get("disagreeing")) == (h5["n"], h5["disagreeing"])
        and all(type(found.get(name)) is int and found[name] <= h5["disagreeing"] for name in H5_CAUSES)
        and list(_get(found, "over") or ()) == list(H5_SIZES),
        "post_hoc.h5 must split the months of H5",
    )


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
    over = [_get(stored, "headline", "P", "disagree_counts", key) for key in ("1e-09", "0.01", "0.5", "1.0")]
    _require(
        all(type(n) is int for n in over) and over == sorted(over, reverse=True),
        "the counts over 0.01, 0.5 and 1.0 must be whole numbers that do not grow with the limit",
    )
    _check_post_hoc(stored, h5)
    commit = _get(stored, "pinned_commit")
    _require(isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit) is not None, "no pinned commit")
    return rates


def _label(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _record_post_hoc(ledger: Ledger, stored: dict[str, Any]) -> None:
    """The size of the disagreements, the drought classes they change, and the split of the months behind H5."""

    def share(key: str, part: int, whole: int, how: str) -> None:
        ledger.derive(f"diverge-{key}", part / whole, pct(part / whole), [RESULTS29], how)

    counts, months = stored["headline"]["P"]["disagree_counts"], stored["headline"]["P"]["months"]
    for name, key in (("0.5", "over-half"), ("1.0", "over-one")):
        metric = f"headline.P.disagree_counts.{name}"
        ledger.add(f"diverge-{key}", counts[name], count(counts[name]), RESULTS29, metric)
        share(f"{key}-share", counts[name], months, f"{metric} over headline.P.months")
    for name, row in stored["post_hoc"]["drought_classes"].items():
        for part in ("months", "leave", "enter"):
            metric = f"post_hoc.drought_classes.{name}.{part}"
            ledger.add(f"diverge-drought{name}-{part}", row[part], count(row[part]), RESULTS29, metric)
    found = stored["post_hoc"]["h5"]
    for name, key in H5_CAUSES.items():
        share(f"h5-{key}-share", found[name], found["disagreeing"], f"post_hoc.h5.{name} over disagreeing")
    for name, key in H5_SIZES.items():
        share(f"h5-{key}-share", found["over"][name], found["months"], f"post_hoc.h5.over.{name} over months")
    # T is necessary only together with other mechanisms, so its episodes are a sum over the labels that hold it
    labels = [label for label in stored["attribution"]["episodes_by_label"] if "T" in label.split("+")]
    total = sum(stored["attribution"]["episodes_by_label"][label] for label in labels)
    how = f"sum of attribution.episodes_by_label over {', '.join(labels)}"
    ledger.derive("diverge-with-t-episodes", total, count(total), [RESULTS29], how)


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
    _record_post_hoc(ledger, stored)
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
