"""Manuscript 2, Figure 1: the stage chain of every REFIMPL-31 pair.

Rows are pairs, columns are the stages in the registered order. A cell is the share of the
divisions whose class at that stage is numerically identical or equivalent; a blank cell is a
stage one side of the pair does not expose. Source: ``results/attribution.json``, ``class_counts``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from _pipeline import FULL_WIDTH_IN, PAIRS31, RESULTS31, SEQUENTIAL, STAGE_LABELS, STUDY31, Ledger, save, style
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import ABOVE_REPORTING_PRECISION, DIFFERENCE_CLASSES  # noqa: E402

SAME = DIFFERENCE_CLASSES[:2]
CLASSES = {*DIFFERENCE_CLASSES, ABOVE_REPORTING_PRECISION}


def render(out: Path, ledger: Ledger) -> None:
    attribution = ledger.json(RESULTS31 / "attribution.json", STUDY31)
    pairs = {name for name, entry in attribution.items() if "compared_stages" in entry}
    if pairs != set(PAIRS31):
        raise SystemExit(f"attribution pairs differ from PAIRS31: {sorted(pairs ^ set(PAIRS31))}")
    stages = list(STAGE_LABELS)
    share = np.full((len(PAIRS31), len(stages)), np.nan)
    for row, pair in enumerate(PAIRS31):
        entry = attribution[pair]
        compared = entry["compared_stages"]
        if compared != [stage for stage in stages if stage in compared]:
            raise SystemExit(f"{pair}: stages {compared} are not in the registered order {stages}")
        for stage in compared:
            counts = entry["class_counts"][stage]
            if unknown := set(counts) - CLASSES:
                raise SystemExit(f"{pair} {stage}: classes {sorted(unknown)} are not the registered difference classes")
            share[row, stages.index(stage)] = sum(counts.get(name, 0) for name in SAME) / sum(counts.values())
    with style():
        fig = Figure(figsize=(FULL_WIDTH_IN, 3.4), layout="constrained")
        ax = fig.add_subplot()
        mesh = ax.pcolormesh(
            np.ma.masked_invalid(share), cmap=SEQUENTIAL, vmin=0, vmax=1, edgecolors="white", linewidth=0.5
        )
        ax.set_xticks(np.arange(len(stages)) + 0.5, [STAGE_LABELS[stage] for stage in stages], rotation=90)
        ax.set_yticks(np.arange(len(PAIRS31)) + 0.5, PAIRS31)
        ax.invert_yaxis()
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        fig.colorbar(mesh, ax=ax, pad=0.01, label="Share of divisions numerically identical or equivalent")
        save(fig, out, "figure1-stage-chain.pdf")
