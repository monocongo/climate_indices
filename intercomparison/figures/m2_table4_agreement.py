"""Manuscript 2, Table 4: final-index agreement for the standard-family pairs of REFIMPL-31 (exploratory).

Per pair and index: the median over divisions of the per-division mean absolute difference, the
largest per-division maximum ``d``, the median share of months that change Palmer category and,
against nClimDiv, the median share in the same category. The headers do not say "class": Table 2
uses "same class" for the registered criterion on ``d``. Source: ``results/exploratory.json``.
"""

from __future__ import annotations

from pathlib import Path

from _pipeline import PAIRS31, PAIRS_M2, RESULTS31, STAGE_LABELS, STUDY31, Ledger, pair_tex, pct, sig, slug, write_table

INDICES = ("pdsi", "phdi", "pmdi")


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
