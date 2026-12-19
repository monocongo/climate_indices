"""Manuscript 2, Figure 1: the stage chain of the standard-family pairs of REFIMPL-31.

Rows are pairs, columns are the stages in the registered order that a shown pair exposes. A cell is the share of the
divisions whose class at that stage is numerically identical or equivalent; a blank cell is a
stage one side of the pair does not expose. Source: ``results/attribution.json``, ``class_counts``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from _pipeline import (
    FULL_WIDTH_IN,
    PAIRS31,
    PAIRS_M2,
    RESULTS31,
    SEQUENTIAL,
    STAGE_LABELS,
    STUDY31,
    Ledger,
    save,
    style,
)
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import ABOVE_REPORTING_PRECISION, DIFFERENCE_CLASSES  # noqa: E402

SAME = DIFFERENCE_CLASSES[:2]
CLASSES = {*DIFFERENCE_CLASSES, ABOVE_REPORTING_PRECISION}


def _share(pair: str, stage: str, counts: dict[str, int], divisions: int) -> float:
    if unknown := set(counts) - CLASSES:
        raise SystemExit(f"{pair} {stage}: classes {sorted(unknown)} are not the registered difference classes")
    if not divisions or sum(counts.values()) != divisions:
        raise SystemExit(f"{pair} {stage}: class counts do not cover the {divisions} divisions")
    return sum(counts.get(name, 0) for name in SAME) / divisions


def render(out: Path, ledger: Ledger) -> None:
    attribution = ledger.json(RESULTS31 / "attribution.json", STUDY31)
    pairs = {name for name, entry in attribution.items() if "compared_stages" in entry}
    if pairs != set(PAIRS31):
        raise SystemExit(f"attribution pairs differ from PAIRS31: {sorted(pairs ^ set(PAIRS31))}")
    order = list(STAGE_LABELS)
    stages = [stage for stage in order if any(stage in attribution[pair]["compared_stages"] for pair in PAIRS_M2)]
    share = np.full((len(PAIRS_M2), len(stages)), np.nan)
    for pair in PAIRS31:  # every registered pair is checked; only the standard-family pairs are drawn
        entry = attribution[pair]
        compared = entry["compared_stages"]
        if compared != [stage for stage in order if stage in compared]:
            raise SystemExit(f"{pair}: stages {compared} are not in the registered order {order}")
        for stage in compared:
            value = _share(pair, stage, entry["class_counts"][stage], len(entry["units"]))
            if pair in PAIRS_M2:
                share[PAIRS_M2.index(pair), stages.index(stage)] = value
    with style():
        fig = Figure(figsize=(FULL_WIDTH_IN, 3.4), layout="constrained")
        ax = fig.add_subplot()
        mesh = ax.pcolormesh(
            np.ma.masked_invalid(share), cmap=SEQUENTIAL, vmin=0, vmax=1, edgecolors="white", linewidth=0.5
        )
        ax.set_xticks(np.arange(len(stages)) + 0.5, [STAGE_LABELS[stage] for stage in stages], rotation=90)
        ax.set_yticks(np.arange(len(PAIRS_M2)) + 0.5, PAIRS_M2)
        ax.invert_yaxis()
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        fig.colorbar(mesh, ax=ax, pad=0.01, label="Share of divisions numerically identical or equivalent")
        save(fig, out, "figure1-stage-chain.pdf")
