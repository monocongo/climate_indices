"""Manuscript 2, Table 5 (supplement, post hoc): ``pdi.f`` in one process against one process per division.

Months where the double-precision ``pdi.f`` differs from the library by more than the stored
tolerance, in the registered 344-division run and in the rerun with one division per process.
The analysis was chosen after the H2a verdict was read (pre-registration Amendment 5). Source:
``results/exploratory-pdi-per-process.json``.
"""

from __future__ import annotations

from pathlib import Path

from _pipeline import RESULTS31, STAGE_LABELS, STUDY31, Ledger, count, pct, sig, write_table

INDICES = ("pdsi", "phdi", "pmdi")
CATEGORY = "same_category_as_nclimdiv_in_the_median_division"
RUNS = (("registered", "registered_single_process_vs_library"), ("per-process", "one_process_per_division_vs_library"))


def render(out: Path, ledger: Ledger) -> None:
    source = RESULTS31 / "exploratory-pdi-per-process.json"
    stored = ledger.json(source, STUDY31)
    z = stored["z_max_abs_difference_to_library"]
    ledger.add("perproc-z-max-abs", z, sig(z, 2), source, "z_max_abs_difference_to_library")
    ledger.add("perproc-tolerance", stored["tolerance"], sig(stored["tolerance"], 1), source, "tolerance")
    body = []
    for index in INDICES:
        cells = [STAGE_LABELS[index]]
        for run, name in RUNS:
            values, key, metric = stored[index][name], f"perproc-{index}-{run}", f"{index}.{name}"
            cells += [
                ledger.add(f"{key}-months", values["months"], count(values["months"]), source, f"{metric}.months"),
                ledger.add(
                    f"{key}-divisions", values["divisions"], count(values["divisions"]), source, f"{metric}.divisions"
                ),
                ledger.add(f"{key}-max", values["max_abs"], sig(values["max_abs"], 3), source, f"{metric}.max_abs"),
            ]
            last = values["months_in_last_24"]
            in_last = ledger.add(f"{key}-last-24", last, count(last), source, f"{metric}.months_in_last_24")
        shares = f"{index}.{CATEGORY}"
        for key, name in (("registered", "registered_single_process"), ("per-process", "one_process_per_division")):
            same = stored[index][CATEGORY][name]["as_computed"]  # the rule of Table 4
            ledger.add(f"perproc-{index}-{key}-same", same, pct(same), source, f"{shares}.{name}.as_computed")
        cells.append(in_last)  # shown for the per-process run only; the registered count is in the ledger
        body.append(cells)
    head = [
        r"\multicolumn{8}{l}{\emph{Post hoc}: chosen after the H2a verdict was read (pre-registration Amendment 5)} \\",
        r"\midrule",
        r" & \multicolumn{3}{c}{Registered run (one process)} & \multicolumn{4}{c}{One process per division} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}",
        r"Index & Months & Divisions & Max & Months & Divisions & Max & In last 24 months \\",
    ]
    write_table(out, "table5-pdi-per-process.tex", "lrrrrrrr", head, body)
