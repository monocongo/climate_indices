"""Manuscript 2, Figure 3: the largest PDSI difference per division, as an empirical CDF per pair.

``d`` is the row 5 (difference class) value of each division for stage ``pdsi`` in
``results/metrics.json.gz``. Vertical lines mark the reporting precision (0.005), 0.5, and 1,
the width of Palmer's classes between -4 and -1 and between 1 and 4 (pre-registration class
edges). Pairs whose ``d`` is 0 in every division cannot be drawn on a log axis and are named
in the legend instead. Only the standard-family pairs are drawn.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from _pipeline import (
    CATEGORICAL,
    FULL_WIDTH_IN,
    PAIRS31,
    PAIRS_M2,
    RESULTS31,
    STUDY31,
    Ledger,
    pct,
    save,
    slug,
    style,
)
from matplotlib.figure import Figure

PANELS = tuple(
    (title, tuple(pair for pair in pairs if pair in PAIRS_M2))
    for title, pairs in (("Between implementations", PAIRS31[2:9]), ("Against nClimDiv", PAIRS31[9:]))
)
PRODUCT = "library-python/pdsi vs nclimdiv"
IDENTICAL = PAIRS31[:2]  # the check below is on every registered pair
LINES = ((0.005, "0.005", "center"), (0.5, "0.5 ", "right"), (1.0, " 1", "left"))
DASHES = ("-", "--", "-.", ":")


def _pdsi_values(records: list[dict[str, Any]]) -> tuple[dict[str, list[float]], list[float]]:
    """``d`` of every division by pair, and the share of months in nClimDiv's category in every division."""
    d: dict[str, list[float]] = defaultdict(list)
    same: list[float] = []
    for record in records:
        if record["options"].get("stage") != "pdsi":
            continue
        if record["row"] == 5:
            d[record["options"]["pair"]].append(record["values"]["d"])
        elif record["row"] == 7 and record["options"]["pair"] == PRODUCT:
            same.append(record["values"]["same_class"])
    return d, same


def render(out: Path, ledger: Ledger) -> None:
    source = RESULTS31 / "metrics.json.gz"
    d, same = _pdsi_values(ledger.json(source, STUDY31)["records"])
    if set(d) != set(PAIRS31):
        raise SystemExit(f"metrics pairs differ from PAIRS31: {sorted(set(d) ^ set(PAIRS31))}")
    divisions = {len(values) for values in d.values()}
    if len(divisions) != 1:
        raise SystemExit(f"pairs cover different numbers of divisions: {sorted(divisions)}")
    zero = {pair for pair in PAIRS31 if not any(d[pair])}
    if zero != set(IDENTICAL) or any(value <= 0 for pair in PAIRS31[2:] for value in d[pair]):
        raise SystemExit("the pairs with d = 0 are no longer exactly the two library backend pairs")
    n = divisions.pop()
    if len(same) != n:
        raise SystemExit(f"{PRODUCT}: {len(same)} category shares for {n} divisions")
    how = f"min over divisions of same_class, row 7, stage pdsi, {PRODUCT}"
    ledger.derive(f"agree-{slug(PRODUCT)}-pdsi-same-min", min(same), pct(min(same)), [source], how)
    with style():
        fig = Figure(figsize=(FULL_WIDTH_IN, 4.2), layout="constrained")
        axes = fig.subplots(1, 2, sharex=True, sharey=True)
        for ax, (title, pairs) in zip(axes, PANELS, strict=True):
            for k, pair in enumerate(pairs):
                x = np.sort(d[pair])
                ax.step(
                    x, np.arange(1, n + 1) / n, where="post", color=CATEGORICAL[k], linestyle=DASHES[k % 4], label=pair
                )
            for value, label, align in LINES:
                ax.axvline(value, color="0.6", linewidth=0.6, linestyle=":")
                ax.text(value, 1.01, label, transform=ax.get_xaxis_transform(), ha=align, va="bottom", fontsize=6)
            ax.set_xscale("log")
            ax.set_title(title, pad=10)
            ax.set_xlabel("Largest PDSI difference in a division, $d$")
            if pairs[0] == PAIRS31[2]:
                ax.plot(
                    [],
                    [],
                    " ",
                    label="not drawn, $d$ = 0 in every division:\n"
                    + ",\n".join(pair for pair in IDENTICAL if pair in PAIRS_M2),
                )
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
        axes[0].set_ylabel(f"Share of the {n} divisions")
        save(fig, out, "figure3-max-d-ecdf.pdf")
