"""Manuscript 2, Table 4: final-index agreement for the standard-family pairs of REFIMPL-31 (exploratory).

Per pair and index: the median over divisions of the per-division mean absolute difference, the
largest per-division maximum ``d``, the median share of months that change Palmer category and,
against nClimDiv, the median share in the same category. The headers do not say "class": Table 2
uses "same class" for the registered criterion on ``d``. Source: ``results/exploratory.json``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from _pipeline import (
    PAIRS31,
    PAIRS_M2,
    RESULTS31,
    STAGE_LABELS,
    STUDY31,
    Ledger,
    pair_tex,
    pct,
    rebuilt,
    sig,
    slug,
    write_table,
)

INDICES = ("pdsi", "phdi", "pmdi")
CATEGORY_RULE = RESULTS31 / "category-rule-v3.4.1.json"  # the same shares under the rule of the recursion study


def _other_rule(ledger: Ledger, summary: dict[str, Any]) -> None:
    """How far the other boundary rule would move a percentage of this table, as printed (post hoc, rebuilt arrays)."""
    record = ledger.json(CATEGORY_RULE, STUDY31)
    rebuilt(record, CATEGORY_RULE.name)
    moves = []
    for pair in PAIRS_M2:
        if set(record["pairs"][pair]) != {name for name in INDICES if name in summary[pair]}:
            raise SystemExit(f"{CATEGORY_RULE.name} does not cover the indices of {pair}")
        for index, rows in record["pairs"][pair].items():
            drier, farther, values = rows["drier"], rows["farther_from_zero"], summary[pair][index]
            for name in ("median_share", "median_same_class"):
                if values.get(name) != drier.get(name):
                    raise SystemExit(f"{CATEGORY_RULE.name} does not give the registered {name} of {pair}, {index}")
                if values.get(name) is not None:
                    moves.append(abs(float(pct(farther[name])) - float(pct(drier[name]))))
    largest = max(moves)
    how = "largest change of a printed percentage between pairs.*.*.drier and farther_from_zero, in points"
    ledger.derive("agree-category-rule-max-change", round(largest, 6), f"{largest:.1f}", [CATEGORY_RULE], how)


def render(out: Path, ledger: Ledger) -> None:
    source = RESULTS31 / "exploratory.json"
    summary = ledger.json(source, STUDY31)
    if set(summary) != set(PAIRS31):
        raise SystemExit(f"exploratory pairs differ from PAIRS31: {sorted(set(summary) ^ set(PAIRS31))}")
    body = []
    for pair in PAIRS_M2:
        for i, index in enumerate(name for name in INDICES if name in summary[pair]):
            values, key, metric = summary[pair][index], f"agree-{slug(pair)}-{index}", f"{pair}.{index}"
            same = values.get("median_same_class")
            cells = [
                pair_tex(pair) if i == 0 else "",
                STAGE_LABELS[index],
                ledger.add(
                    f"{key}-mae", values["median_mae"], sig(values["median_mae"], 2), source, f"{metric}.median_mae"
                ),
                ledger.add(f"{key}-max-d", values["max_d"], sig(values["max_d"], 3), source, f"{metric}.max_d"),
                ledger.add(
                    f"{key}-change",
                    values["median_share"],
                    pct(values["median_share"]),
                    source,
                    f"{metric}.median_share",
                ),
                ""
                if same is None
                else ledger.add(f"{key}-same", same, pct(same), source, f"{metric}.median_same_class"),
            ]
            body.append(cells)
    head = [
        r"Pair & Index & Median MAE & Max $d$ & \shortstack[r]{Category\\change (\%)} & \shortstack[r]{Same category,\\nClimDiv (\%)} \\"
    ]
    write_table(out, "table4-agreement.tex", "p{4.6cm}lrrrr", head, body)
    _other_rule(ledger, summary)
