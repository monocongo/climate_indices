"""Manuscript 2: what separates ``JonKing93/pdsi`` from the library, by post hoc variants of the registered run.

Sources: ``variants.json``, ``largest-difference-v3.4.1.json`` and ``entry-point-v3.4.1.json`` of
``intercomparison/studies/palmer-jonking93-variants``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from _pipeline import (
    RESULTS31,
    RESULTS_JONKING93,
    STUDY31,
    STUDY_JONKING93,
    Ledger,
    count,
    month_words,
    pct,
    rebuilt,
    rel,
    sig,
)

RECORD = RESULTS_JONKING93 / "variants.json"
LARGEST = RESULTS_JONKING93 / "largest-difference-v3.4.1.json"
DRIVER = RESULTS_JONKING93 / "entry-point-v3.4.1.json"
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


def _largest(ledger: Ledger, record: dict[str, Any], variants: dict[str, Any]) -> None:
    """The month of the largest PDSI difference, and its cause."""
    rebuilt(record, LARGEST.name)
    largest = record["largest"]
    stored = variants["registered_inputs"]["as_published"]["own_recursion"]["max_abs"]
    if abs(largest["difference"] - stored) > record["limits"]["monthly"]:
        raise SystemExit("the largest difference of the rebuilt arrays is not that of variants.json")
    if any(
        found["missing_or_negative"] or not found["same_in_both"]
        for found in (record["inputs"][name] for name in ("pet", "precips"))
    ):
        raise SystemExit("the inputs of the two calculations differ, or have a missing or negative value")
    ledger.add("jk-largest-division", largest["division"], largest["division"], LARGEST, "largest.division")
    month = largest["month"]
    ledger.derive("jk-largest-month", month, month_words(month), [LARGEST], "largest.month, in words")
    for side in ("library", "package"):
        value = largest[side]["pdsi"]
        text = f"{value:.2f}" if value >= 0 else rf"\ensuremath{{{value:.2f}}}"
        ledger.add(f"jk-largest-{side}", value, text, LARGEST, f"largest.{side}.pdsi")
    delta = record["month"]["delta"]
    if delta["library"] != 0:
        raise SystemExit("the library's loss coefficient in that month is not zero")
    text = rf"\ensuremath{{{delta['package']:.2f}}}"
    ledger.add("jk-largest-delta", delta["package"], text, LARGEST, "month.delta.package")
    left = record["the_month_with_the_loss_floored"]["own_recursion"]["difference"]
    metric = "the_month_with_the_loss_floored.own_recursion.difference"
    ledger.add("jk-largest-floored", left, f"{left:.2f}", LARGEST, metric)


def _driver(ledger: Ledger, record: dict[str, Any]) -> None:
    """The study driver against the package's own ``pdsi()`` with the same PE."""
    arrays = rebuilt(record, DRIVER.name)
    if not (record["within_limits"] and record["the_copy_repeats_pdsi_bit_for_bit"]):
        raise SystemExit("the driver no longer repeats pdsi() on the divisions tested")
    if max(record["largest"].values()) != record["largest"]["z"]:
        raise SystemExit("a stage of the driver differs from pdsi() by more than Z does")
    *most, last = sorted(record["divisions"])
    ledger.derive(
        "jk-driver-divisions", [*most, last], f"{', '.join(most)} and {last}", [DRIVER], "the names in divisions"
    )
    ledger.add("jk-driver-max", record["largest"]["z"], sig(record["largest"]["z"], 2), DRIVER, "largest.z")
    largest = arrays["largest_difference"]["difference"]
    ledger.add("rebuilt-max-d", largest, sig(largest, 2), DRIVER, "arrays.largest_difference.difference")
    moved = len(arrays["difference_classes_that_moved"])
    ledger.add("rebuilt-labels-moved", moved, count(moved), DRIVER, "arrays.difference_classes_that_moved")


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
    largest, driver = ledger.json(LARGEST, STUDY_JONKING93), ledger.json(DRIVER, STUDY_JONKING93)
    if largest["arrays"] != driver["arrays"]:
        raise SystemExit("the two post hoc records were made from other arrays")
    _largest(ledger, largest, record)
    _driver(ledger, driver)
