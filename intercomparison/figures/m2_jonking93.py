"""Manuscript 2: what separates ``JonKing93/pdsi`` from the library, by post hoc variants of the registered run.

Source: ``variants.json`` of ``intercomparison/studies/palmer-jonking93-variants``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from _pipeline import RESULTS31, RESULTS_JONKING93, STUDY31, STUDY_JONKING93, Ledger, count, pct, rel

RECORD = RESULTS_JONKING93 / "variants.json"
VARIANTS = ("as_published", "loss_floored", "monthly_t", "one_run", "all_three")
RECURSIONS = {"own": "own_recursion", "library": "library_recursion"}


def _check(record: dict[str, Any], registered: dict[str, Any]) -> None:
    if record["environment"]["git_dirty"]:
        raise SystemExit("variants.json was written from a checkout with uncommitted files")
    unpatched = record["registered_inputs"]["as_published"]["own_recursion"]
    if (unpatched["median_division_mae"], unpatched["max_abs"]) != (
        round(registered["median_mae"], 6),
        round(registered["max_d"], 6),
    ):
        raise SystemExit("the unpatched variant is not the registered run")
    rest = record["registered_inputs"]["all_three"]["library_recursion"]
    if rest["median_division_mae"] > 0.0005 or rest["divisions_over_5"]:
        raise SystemExit("the three causes no longer account for the difference")


def render(out: Path, ledger: Ledger) -> None:  # NOSONAR (S1172) make.py calls render(out, ledger) on every module
    record = ledger.json(RECORD, STUDY_JONKING93)
    _check(record, ledger.json(RESULTS31 / "exploratory.json", STUDY31)["library-python/pdsi vs jonking93"]["pdsi"])
    ledger.studies[STUDY_JONKING93] = {
        "record": rel(RECORD),
        "record_sha256": ledger.sources[rel(RECORD)]["sha256"],
        "harness_commit": record["environment"]["git_commit"],
    }
    for variant in VARIANTS:
        for short, recursion in RECURSIONS.items():
            key, metric = f"jk-{variant.replace('_', '-')}-{short}", f"registered_inputs.{variant}.{recursion}"
            found = record["registered_inputs"][variant][recursion]
            mae, largest, over = (found[name] for name in ("median_division_mae", "max_abs", "divisions_over_5"))
            ledger.add(f"{key}-mae", mae, f"{mae:.3f}", RECORD, f"{metric}.median_division_mae")
            ledger.add(f"{key}-max-d", largest, f"{largest:.1f}", RECORD, f"{metric}.max_abs")
            ledger.add(f"{key}-over-5", over, count(over), RECORD, f"{metric}.divisions_over_5")
        metric = f"ncei_inputs.{variant}.own_recursion.same_category.as_computed"
        share = record["ncei_inputs"][variant]["own_recursion"]["same_category"]["as_computed"]
        ledger.add(f"jk-{variant.replace('_', '-')}-ncei-same", share, pct(share), RECORD, metric)
