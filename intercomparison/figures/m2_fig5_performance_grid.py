"""Manuscript 2, Figure 5: ``pdsi()`` over the full T4 grid by thread count.

Two panels share the thread axis (1, 2, 4 and 8). Left: wall clock on a log axis, one line per backend and
block count (8 or 64 blocks; colour for the backend, line style for the blocks), the median with bars from
the minimum to the maximum, and the two one-eager-block medians as horizontal lines. Right: efficiency,
``T(1) / (n T(n))`` against one thread at the same block count, with the ideal at 1. Four threads, the number
of "Super" cores of the measuring machine, is marked. No cause is drawn for the 8-thread slowdown: core speed
was not isolated from memory pressure. Only ``pdsi()`` is drawn; the file's ``scpdsi()`` lines are not read.
Source: ``benchmarks/results/palmer_performance_grid_*.json``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from _pipeline import CATEGORICAL, FULL_WIDTH_IN, Ledger, performance, performance_row, save, style
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator, ScalarFormatter

THREADS = (1, 2, 4, 8)
BLOCKS = (8, 64)
BACKENDS = (("python", "Python", CATEGORICAL[4], "o"), ("rust", "Rust", CATEGORICAL[5], "s"))
LINESTYLES = {8: "-", 64: "--"}
GRID = {"workload": "grid", "implementation": "climate_indices", "index": "pdsi"}


def _row(doc: dict[str, Any], **match: Any) -> tuple[int, dict[str, Any]]:
    i, row = performance_row(doc, **GRID, **match)
    if row.get("equivalence_passed") is not True:
        raise SystemExit(f"grid {match}: its output did not pass the equivalence check")
    return i, row


def render(out: Path, ledger: Ledger) -> None:
    path, doc = performance(ledger, "grid")
    hardware = doc.get("hardware")
    levels = hardware.get("core_levels") if isinstance(hardware, dict) else None
    cores = {level.get("name"): level.get("physical_cores") for level in levels or [] if isinstance(level, dict)}
    if type(cores.get("Super")) is not int:
        raise SystemExit("the hardware record does not give the number of Super cores")
    lines, eager, used = {}, {}, []
    for backend, *_ in BACKENDS:
        _, row = _row(doc, mode="block", backend=backend)
        eager[backend] = row["summary"]["median_s"]
        used.append(row)
        for blocks in BLOCKS:
            found = [_row(doc, mode="pool", backend=backend, blocks=blocks, threads=n) for n in THREADS]
            rows = [row["summary"] for _, row in found]
            used.extend(row for _, row in found)
            if backend == BACKENDS[0][0]:  # the legend names the block counts; each is read from its stored row
                i, row = found[0]
                ledger.add(f"perf-grid-blocks-{blocks}", row["blocks"], f"{row['blocks']}", path, f"rows.{i}.blocks")
            lines[backend, blocks] = {key: np.array([s[key] for s in rows]) for key in ("median_s", "min_s", "max_s")}
    sizes = [(row.get("n_series"), row.get("n_months")) for row in used]
    if not all(type(n) is int for size in sizes for n in size) or len(set(sizes)) != 1:
        raise SystemExit("the grid rows do not all cover the same series and months")
    with style():
        fig = Figure(figsize=(FULL_WIDTH_IN, 3.6), layout="constrained")
        wall, efficiency = fig.subplots(1, 2, sharex=True)
        for (backend, blocks), summary in lines.items():
            name, color, marker = next((n, c, m) for b, n, c, m in BACKENDS if b == backend)
            median = summary["median_s"]
            wall.errorbar(
                THREADS,
                median,
                yerr=[median - summary["min_s"], summary["max_s"] - median],
                color=color,
                linestyle=LINESTYLES[blocks],
                marker=marker,
                markersize=3,
                capsize=2,
                label=f"{name}, {blocks} blocks",
            )
            efficiency.plot(
                THREADS,
                median[0] / (np.array(THREADS) * median),
                color=color,
                linestyle=LINESTYLES[blocks],
                marker=marker,
                markersize=3,
            )
        for backend, name, color, _ in BACKENDS:
            wall.axhline(eager[backend], color=color, linewidth=0.8, linestyle=":", label=f"{name}, one eager block")
        efficiency.axhline(1, color="0.5", linewidth=0.8, linestyle=":")
        efficiency.text(THREADS[-1], 1.0, "ideal", ha="right", va="bottom", fontsize=6.5, color="0.4")
        for ax in (wall, efficiency):
            ax.axvline(cores["Super"], color="0.6", linewidth=0.6, linestyle=":")
            ax.set_xscale("log", base=2)
            ax.set_xticks(THREADS)
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xlabel("Threads")
        wall.text(
            cores["Super"],
            1.01,
            f"{cores['Super']} \u201cSuper\u201d cores",
            transform=wall.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=6,
        )
        wall.set_yscale("log")
        wall.set_ylabel("Wall clock (s)")
        efficiency.set_ylim(0, 1.1)
        efficiency.set_ylabel(r"Efficiency, $T(1)\,/\,(n\,T(n))$")
        handles, labels = wall.get_legend_handles_labels()
        order = sorted(range(len(labels)), key=lambda i: "eager" in labels[i])  # the four lines, then the references
        fig.legend(
            [handles[i] for i in order], [labels[i] for i in order], loc="outside lower center", ncols=3, frameon=False
        )
        save(fig, out, "figure5-performance-grid.pdf")
