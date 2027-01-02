"""The category columns of the agreement table under both rules for a value on a class boundary (issue 2050, post hoc).

The registered comparison puts a value on a boundary in the drier class. The recursion study
(``../palmer-recursion-categories``) puts it in the class farther from zero. They differ on the wet side only: +2.00 is
"slightly wet" under the first rule and "moderately wet" under the second, and -2.00 is "moderate drought" under both.

The script first computes the registered columns again and stops unless each equals the stored value. It changes no
stored result.

usage:
    category_rule.py --work DIR [--results DIR] [--allow-dirty]
        DIR is the work directory of the v3.4.1 rerun: the kept one, or one that ``rebuilt.py`` accepts.
        Writes RESULTS/category-rule-v3.4.1.json.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
SIBLINGS = ("palmer-matched-inputs", "refimpl-31-palmer", "palmer-recursion-categories")
sys.path[:0] = [*(str(HERE.parent / name) for name in SIBLINGS), str(HERE.parents[1] / "figures")]
import matched  # noqa: E402
import rebuilt  # noqa: E402
import study  # noqa: E402
from _pipeline import PAIRS_M2, pct  # noqa: E402
from categories import category  # noqa: E402

NAME = "category-rule-v3.4.1.json"
STORED = HERE / "results/exploratory-v3.4.1.json"
PRODUCT = "nclimdiv"


def drier(values: np.ndarray) -> np.ndarray:
    """The registered rule, as a class from -5 to 5."""
    codes: np.ndarray = study.metrics.classify(values.ravel(), study.PDSI_EDGES, "upper_inclusive") - 5
    return codes.reshape(values.shape)


RULES = {"drier": drier, "farther_from_zero": category}


def columns(a: np.ndarray, b: np.ndarray, *, product: bool) -> dict[str, Any]:
    """One row of the table: each rule's columns, and the division-months that only one rule counts as a change."""
    finite = np.isfinite(a) & np.isfinite(b)
    if not finite.all():
        raise SystemExit("a month without a value: the two rules are defined here for complete series only")
    changed = {name: rule(a) != rule(b) for name, rule in RULES.items()}
    out: dict[str, Any] = {}
    for name, months in changed.items():
        share = float(np.median(months.mean(axis=1)))
        out[name] = {"months_in_different_classes": int(months.sum()), "median_share": share, "printed": pct(share)}
        if product:
            same = float(np.median((~months).mean(axis=1)))
            out[name] |= {"median_same_class": same, "printed_same": pct(same)}
    first, second = changed.values()
    return {
        **out,
        "only_the_drier_rule_counts_a_change": int((first & ~second).sum()),
        "only_the_farther_rule_counts_a_change": int((second & ~first).sum()),
        "a_printed_percentage_changes": any(
            out["drier"][key] != out["farther_from_zero"][key]
            for key in ("printed", "printed_same")
            if key in out["drier"]
        ),
    }


def require_stored(pair: str, index: str, row: dict[str, Any], stored: dict[str, Any]) -> None:
    for key in ("median_share", "median_same_class"):
        if row["drier"].get(key) != stored.get(key):
            raise SystemExit(
                f"{pair}, {index}: {key} is {row['drier'].get(key)}, the stored value is {stored.get(key)}"
            )


def document(work: Path) -> dict[str, Any]:
    arrays = rebuilt.accept(work)
    stored = study.contract.read_json(STORED)
    divisions = study.all_divisions()
    names = sorted({name for pair in PAIRS_M2 for name in pair.split(" vs ")})
    runs = {name: study.load_run(name, work, divisions) for name in names}
    table: dict[str, Any] = {}
    for pair in PAIRS_M2:
        a, b = (runs[name] for name in pair.split(" vs "))
        if a is None or b is None:
            raise SystemExit(f"run absent: {pair}")
        table[pair] = {}
        for index in (name for name in study.INDEXES if name in stored[pair]):
            row = columns(a[index], b[index], product=pair.endswith(PRODUCT))
            require_stored(pair, index, row, stored[pair][index])
            table[pair][index] = row
    return {
        "schema_version": 1,
        "post_hoc": True,
        "arrays": arrays,
        "division_months": len(divisions) * study.MONTHS,
        "rules": {
            "drier": "a value on a boundary is in the drier class (registered)",
            "farther_from_zero": "a value on a boundary is in the class farther from zero (recursion study)",
        },
        # the only months that the choice of a rule can move
        "values_on_a_wet_boundary": {
            name: {
                index: int((drier(run[index]) != category(run[index])).sum()) for index in study.INDEXES if index in run
            }
            for name, run in runs.items()
            if run is not None
        },
        "pairs": table,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The agreement table's category columns under two boundary rules.")
    parser.add_argument("--work", type=study.contract.path_arg, required=True)
    parser.add_argument("--results", type=study.contract.path_arg, default=HERE / "results")
    parser.add_argument("--allow-dirty", action="store_true")
    arguments = parser.parse_args(argv)
    matched.write_record(arguments.results / NAME, lambda: document(arguments.work), allow_dirty=arguments.allow_dirty)


if __name__ == "__main__":
    main()
