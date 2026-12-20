"""Manuscript 2, CONUS drought-month figure: PDSI for July 2012 from the grid and from nClimDiv (REFIMPL-37).

Panel (a) is ``pdsi()`` on the 469,758 nClimGrid land cells, read from the committed extract of the registered
run's ``palmer.zarr``. Panel (b) is the nClimDiv divisional PDSI of the same month
(``tests/fixture/nclimdiv/pdsi.npy``), painted onto the cells through the extract's division index. Both use one
``BrBG`` scale centred on 0 and clipped at -6 and 6 (``gridded-palmer-conus.md``, Figure specifications, as
amended by A6). ``pdsi()`` failed on no cell, so no land cell is NaN; the module stops if one is. This module
also records the numbers the study quotes about the grid, its failures and the hypotheses H1 and H2.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from _pipeline import (
    DIVISIONS37,
    FULL_WIDTH_IN,
    MANIFEST37,
    MANIFEST37_FIRST,
    MANIFEST37_SECOND,
    MAPS37,
    NCLIMDIV,
    NCLIMDIV_START_YEAR,
    PARITY37,
    STUDY37,
    Ledger,
    count,
    draw_map,
    paint_divisions,
    save,
    sig,
    style,
)
from matplotlib.figure import Figure

MONTH = "2012-07"
LIMIT = 6.0  # the scale is clipped here, in PDSI units, on both sides of 0
STANDARD = ("pdsi", "phdi", "pmdi", "zindex")


def _record_numbers(ledger: Ledger, divisions: dict, maps: object) -> None:
    """The counts and outcomes of the registered run, each cited to the committed store that holds it."""
    manifest = ledger.json(MANIFEST37, STUDY37)
    first, second = ledger.json(MANIFEST37_FIRST, STUDY37), ledger.json(MANIFEST37_SECOND, STUDY37)
    parity = ledger.json(PARITY37, STUDY37)
    if {name: record["sha256_float64"] for name, record in first["outputs"].items()} != {
        name: record["sha256_float64"] for name, record in second["outputs"].items()
    }:
        raise SystemExit("H1 no longer holds: the first and second run differ in a float64 digest")
    ledger.add(
        "conus-land-cells", divisions["cells"]["land"], count(divisions["cells"]["land"]), DIVISIONS37, "cells.land"
    )
    divisions_n = len(divisions["per_division"]["pdsi"])
    ledger.add("conus-divisions", divisions_n, count(divisions_n), DIVISIONS37, "per_division.pdsi")
    failed = sum(manifest["failures"]["pdsi"].values())
    ledger.add("conus-pdsi-failures", failed, count(failed), MANIFEST37, "failures.pdsi")
    ledger.add(
        "conus-h1-outputs-compared", len(second["outputs"]), count(len(second["outputs"])), MANIFEST37_SECOND, "outputs"
    )
    ledger.add("conus-h2-cells", parity["cells"], count(parity["cells"]), PARITY37, "cells")
    for name in STANDARD:
        found = parity["outputs"][name]["max_abs_difference"]
        ledger.add(
            f"conus-h2-{name}-max-abs-difference", found, sig(found, 2), PARITY37, f"outputs.{name}.max_abs_difference"
        )


def render(out: Path, ledger: Ledger) -> None:
    maps = ledger.array(MAPS37, STUDY37)
    divisions = ledger.json(DIVISIONS37, STUDY37)
    codes = [str(code) for code in maps["codes"]]
    fixture_codes = ledger.json(NCLIMDIV / "divisions.json", STUDY37)
    reference = ledger.array(NCLIMDIV / "pdsi.npy", STUDY37)
    month = (int(MONTH[:4]) - NCLIMDIV_START_YEAR) * 12 + int(MONTH[5:]) - 1
    if str(maps["month"]) != MONTH or codes != fixture_codes or set(codes) != set(divisions["per_division"]["pdsi"]):
        raise SystemExit("the map extract is not July 2012 on the divisions of the nClimDiv fixture")
    grid = maps["pdsi"]
    if int(np.isfinite(grid).sum()) != divisions["cells"]["land"] or not np.isfinite(grid[maps["division"] >= 0]).all():
        raise SystemExit("a land cell has no PDSI, but pdsi() failed on no cell")
    painted = paint_divisions(maps, reference[:, month])
    if not np.isfinite(painted[maps["division"] >= 0]).all():
        raise SystemExit("a division has no nClimDiv PDSI for the month")
    _record_numbers(ledger, divisions, maps)
    with style():
        fig = Figure(figsize=(FULL_WIDTH_IN, 6.2), layout="constrained")
        axes = fig.subplots(2, 1, sharex=True, sharey=True)
        titles = ("(a) Grid: pdsi() on nClimGrid cells", "(b) nClimDiv climate divisions")
        for ax, title, values in zip(axes, titles, (grid, painted), strict=True):
            image = draw_map(ax, maps, values, cmap="BrBG", vmin=-LIMIT, vmax=LIMIT)
            ax.set_title(title)
            ax.set_ylabel("Latitude (°N)")
        axes[1].set_xlabel("Longitude (°E)")
        fig.colorbar(
            image, ax=axes, orientation="horizontal", extend="both", shrink=0.6, aspect=40, label="PDSI, July 2012"
        )
        save(fig, out, "figure-conus-drought-month.pdf")
