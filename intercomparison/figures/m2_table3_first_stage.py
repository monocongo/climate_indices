"""Manuscript 2, Table 3: the first differing stage of each standard-family pair of REFIMPL-31.

Per pair, the number of divisions whose final index differs above reporting precision, split by
the first compared stage that is neither numerically identical nor equivalent. Source:
``results/verdicts.json``, key ``attribution``.
"""

from __future__ import annotations

from pathlib import Path

from _pipeline import PAIRS31, PAIRS_M2, RESULTS31, STAGE_LABELS, STUDY31, Ledger, count, pair_tex, slug, write_table


def render(out: Path, ledger: Ledger) -> None:
    source = RESULTS31 / "verdicts.json"
    attribution = ledger.json(source, STUDY31)["attribution"]
    if set(attribution) != set(PAIRS31):
        raise SystemExit(f"attribution pairs differ from PAIRS31: {sorted(set(attribution) ^ set(PAIRS31))}")
    order = list(STAGE_LABELS)
    body = []
    for pair in PAIRS31:
        entry = attribution[pair]
        counts = entry["by_first_differing_stage"]
        if unknown := counts.keys() - STAGE_LABELS.keys():
            raise SystemExit(f"{pair}: unknown first differing stages {sorted(unknown)}")
        if pair not in PAIRS_M2:
            continue
        key, metric = f"attr-{slug(pair)}", f"attribution.{pair}"
        stages = sorted(counts.items(), key=lambda item: (-item[1], order.index(item[0])))
        parts = []
        for stage, n in stages:
            name, path = f"{key}-{stage.replace('_', '-')}", f"{metric}.by_first_differing_stage.{stage}"
            parts.append(f"{STAGE_LABELS[stage]} {ledger.add(name, n, count(n), source, path)}")
        first = ", ".join(parts)
        divisions = entry["divisions_with_final_difference"]
        cells = [
            pair_tex(pair),
            ledger.add(
                f"{key}-divisions", divisions, count(divisions), source, f"{metric}.divisions_with_final_difference"
            ),
            first or "none",
            ledger.add(
                f"{key}-unattributed",
                entry["unattributed"],
                count(entry["unattributed"]),
                source,
                f"{metric}.unattributed",
            ),
        ]
        body.append(cells)
    head = [r"Pair & Divisions & First differing stage (divisions) & Unattributed \\"]
    write_table(out, "table3-first-stage.tex", "p{5.4cm}rp{5.6cm}r", head, body)
