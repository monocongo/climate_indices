"""Manuscript 2, Figure 2: where the differing PDSI months are in the record.

For ``pdi_f-supplied-dp`` against the library, the number of PDSI months that differ by more than the
stored tolerance, in each year counted back from the end of the record, for the registered run (one
process) and for the rerun with one process per division. The log axis shows the registered run's
differences spread through the record against the per-process run's, which are all in the last two
years. A year with no difference cannot be drawn on a log axis and is left blank. Source:
``results/exploratory-pdi-per-process.json``, ``months_by_month_from_end`` (element 0 is the last month).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from _pipeline import CATEGORICAL, FULL_WIDTH_IN, RESULTS31, STUDY31, Ledger, count, save, style
from matplotlib.figure import Figure

RUNS = (  # name in the store, legend label, marker for the years with a difference (none where they are in every year)
    ("registered_single_process_vs_library", "Registered run (one process)", ""),
    ("one_process_per_division_vs_library", "One process per division", "o"),
)
LAST_MONTHS = 24  # the months_in_last_24 of exploratory.py
RECORD_MONTHS = 1536  # January 1895 to December 2022, the MONTHS of study.py
DASHES = ("-", "--")


def _per_year(name: str, series: dict) -> np.ndarray:
    """Differing months in each 12-month block from the end of the record, after checking the stored histogram."""
    histogram = series.get("months_by_month_from_end")
    divisions = series.get("divisions")
    if (
        not isinstance(histogram, list)
        or len(histogram) != RECORD_MONTHS
        or type(divisions) is not int
        or any(type(n) is not int or not 0 <= n <= divisions for n in histogram)
        or sum(histogram) != series.get("months")
        or sum(histogram[:LAST_MONTHS]) != series.get("months_in_last_24")
    ):
        raise SystemExit(
            f"{name}: months_by_month_from_end must contain {RECORD_MONTHS} integer counts from 0 to divisions "
            "and match both months and months_in_last_24"
        )
    return np.asarray(histogram).reshape(-1, 12).sum(axis=1)


def render(out: Path, ledger: Ledger) -> None:
    stored = ledger.json(RESULTS31 / "exploratory-pdi-per-process.json", STUDY31)["pdsi"]
    with style():
        fig = Figure(figsize=(FULL_WIDTH_IN, 3.2), layout="constrained")
        ax = fig.subplots()
        for k, (name, label, marker) in enumerate(RUNS):
            years = _per_year(name, stored[name])
            drawn = np.where(years > 0, years, np.nan)
            ax.stairs(
                drawn,
                np.arange(len(years) + 1),
                baseline=None,  # a year with no difference is blank, not a line down to zero
                color=CATEGORICAL[k + 1],
                linestyle=DASHES[k],
                label=f"{label}: {count(stored[name]['months'])} months",
            )
            if marker:  # a run with a few such years would otherwise be two thin verticals
                ax.plot(np.arange(len(years)) + 0.5, drawn, marker, color=CATEGORICAL[k + 1], markersize=3)
        ax.axvline(LAST_MONTHS / 12, color="0.6", linewidth=0.6, linestyle=":")
        ax.text(
            LAST_MONTHS / 12,
            1.01,
            f" ← last {LAST_MONTHS} months",
            transform=ax.get_xaxis_transform(),
            va="bottom",
            fontsize=6,
        )
        ax.set_yscale("log")
        ax.set_xlim(0, RECORD_MONTHS // 12)
        ax.set_xlabel("Years before the end of the record")
        ax.set_ylabel("Differing PDSI months in the year")
        ax.legend(loc="lower right", frameon=False)
        save(fig, out, "figure2-months-from-end.pdf")
