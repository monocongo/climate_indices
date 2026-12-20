"""Manuscript 2, CONUS division-difference figure: the ``pdsi()`` PDSI against nClimDiv, by division (REFIMPL-37).

One map of the 344 climate divisions, each painted with the median absolute difference between its
cosine-weighted grid mean and the nClimDiv series over January 1981 to December 2022 (``per_division.pdsi`` in
``gridded-palmer-conus-divisions.json``), on one sequential scale. ``scpdsi()`` is not drawn
(``gridded-palmer-conus.md``, A6). The distribution across divisions and the median Pearson r are ledger entries.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from _pipeline import (
    DIVISIONS37,
    FULL_WIDTH_IN,
    MAPS37,
    SEQUENTIAL,
    STUDY37,
    Ledger,
    draw_map,
    paint_divisions,
    save,
    style,
)
from matplotlib.figure import Figure

QUANTILES = ("min", "p10", "median", "p90", "max")


def render(out: Path, ledger: Ledger) -> None:
    maps = ledger.array(MAPS37, STUDY37)
    divisions = ledger.json(DIVISIONS37, STUDY37)
    per_division = divisions["per_division"]["pdsi"]
    codes = [str(code) for code in maps["codes"]]
    if set(codes) != set(per_division) or divisions["divisions_without_cells"]:
        raise SystemExit("the map extract and the divisional record do not name the same divisions, all with cells")
    summary = divisions["summary_across_divisions"]["pdsi"]
    difference = np.array([per_division[code]["median_abs_difference"] for code in codes])
    if not np.isfinite(difference).all() or not (
        summary["median_abs_difference"]["min"],
        summary["median_abs_difference"]["max"],
    ) == (
        difference.min(),
        difference.max(),
    ):
        raise SystemExit("the divisional medians do not match their recorded range")
    for quantile in QUANTILES:
        found = summary["median_abs_difference"][quantile]
        ledger.add(
            f"conus-pdsi-mad-{quantile}",
            found,
            f"{found:.3f}",
            DIVISIONS37,
            f"summary_across_divisions.pdsi.median_abs_difference.{quantile}",
        )
    found = summary["pearson_r"]["median"]
    ledger.add(
        "conus-pdsi-r-median", found, f"{found:.3f}", DIVISIONS37, "summary_across_divisions.pdsi.pearson_r.median"
    )
    with style():
        fig = Figure(figsize=(FULL_WIDTH_IN, 3.6), layout="constrained")
        ax = fig.subplots()
        image = draw_map(ax, maps, paint_divisions(maps, difference), cmap=SEQUENTIAL)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        fig.colorbar(
            image,
            ax=ax,
            orientation="horizontal",
            shrink=0.6,
            aspect=40,
            label="Median absolute PDSI difference, grid minus nClimDiv",
        )
        save(fig, out, "figure-conus-division-difference.pdf")
