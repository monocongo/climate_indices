"""Measure how the scPDSI calibration anchor depends on the number of rescaling passes (REFIMPL-33, #1635).

Read-only with respect to the library: the shipped preparation, duration factors,
rescale and recursion are called as they are, and only the loop count differs.
This is a descriptive measurement for a maintainer decision, not a pre-registered study.

Run: ``uv run python scripts/measure_scpdsi_rescale_passes.py``
(writes ``docs/research/reference-papers/scpdsi-rescale-passes.json``).
Exits 1, writing nothing, unless the three-pass PDSI equals ``scpdsi()``'s PDSI
and agrees with the committed oracle PDSI within ``ORACLE_ATOL``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from climate_indices.drought import palmer, self_calibration
from climate_indices.drought._palmer_duration import DurationFactors
from climate_indices.exceptions import ConvergenceError

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixture" / "palmer"
OUTPUT = ROOT / "docs" / "research" / "reference-papers" / "scpdsi-rescale-passes.json"
START_YEAR, CALIBRATION = 1895, (1931, 1990)
SHIPPED_PASSES = 3
CAP = 100
TOLERANCES = (0.05, 0.01, 1e-4)
ORACLE_ATOL = 5e-5


def run_passes(precips: np.ndarray, pet: np.ndarray, awc: float) -> tuple[list[np.ndarray], np.ndarray, int | None]:
    """Return the PDSI after 0..CAP passes, the (CAP + 1, 2) anchor deviations and any failing pass.

    A pass that cannot be applied (the library raises ``ConvergenceError``) ends the
    iteration; the last valid result is carried to the cap.
    """
    series: list[np.ndarray] = []
    deviations: list[tuple[float, float]] = []
    failed_at: int | None = None

    def compute(prepared: Any, original_length: int) -> Any:
        nonlocal failed_at
        palmer._calc_zindex_factors(prepared)
        palmer._calc_scpdsi_k_factors(prepared)
        z = palmer._calc_raw_zindex(prepared).reshape(-1)
        calibration_z = palmer._calibration_values(prepared, z)
        factors = DurationFactors.from_fitted(
            *palmer._scpdsi_duration_factors(calibration_z, self_calibration.WET_SIGN),
            *palmer._scpdsi_duration_factors(calibration_z, self_calibration.DRY_SIGN),
        )
        pdsi, phdi, pmdi = palmer._wells_recursion(z, factors)
        for done in range(CAP + 1):
            window = palmer._calibration_values(prepared, pdsi)
            dry = self_calibration.nan_safe_percentile(window, 0.02)
            wet = self_calibration.nan_safe_percentile(window, 0.98)
            series.append(pdsi[:original_length].copy())
            deviations.append((abs(dry + 4.0), abs(wet - 4.0)))
            if done < CAP:
                try:
                    rescaled = palmer._rescale_scpdsi_zindex(z, dry, wet)
                    pdsi, phdi, pmdi = palmer._wells_recursion(rescaled, factors)
                    z = rescaled
                except ConvergenceError:
                    failed_at = done + 1
                    series.extend([series[-1]] * (CAP - done))
                    deviations.extend([deviations[-1]] * (CAP - done))
                    break
        return palmer._PalmerResult(pdsi[:original_length], phdi, pmdi, z, {})

    palmer._palmer_calculation("scpdsi", compute, precips, pet, awc, START_YEAR, *CALIBRATION, None)
    return series, np.asarray(deviations), failed_at


def anchor_summary(deviations: np.ndarray) -> dict[str, dict[str, float]]:
    """Summarize (divisions, 2) anchor deviations for the 2nd and 98th percentiles."""
    return {
        label: {
            "median": float(np.median(column)),
            "max": float(np.max(column)),
            "within_0.05": float(np.mean(column <= 0.05)),
            "within_0.25": float(np.mean(column <= 0.25)),
        }
        for label, column in zip(("p02", "p98"), deviations.T, strict=True)
    }


def difference_summary(values: np.ndarray, reference: np.ndarray) -> dict[str, float | int]:
    """Summarize PDSI differences over all divisions and months."""
    both_nan = np.isnan(values) & np.isnan(reference)
    difference = np.where(both_nan, 0.0, np.abs(values - reference))
    return {
        "max_abs": float(np.max(difference)),
        "mean_abs": float(np.mean(difference)),
        "months_over_0.05": float(np.mean(difference > 0.05)),
        "months_over_0.5": float(np.mean(difference > 0.5)),
        "divisions_within_atol": int(np.count_nonzero(np.all(difference <= ORACLE_ATOL, axis=1))),
    }


def main() -> int:
    awcs = json.loads((ROOT / "tests" / "fixture" / "palmer_awc.json").read_text())
    divisions = sorted(path.name for path in FIXTURE.iterdir() if path.name.isdigit())
    all_series, all_deviations, oracle = [], [], []
    shipped_mismatch: list[str] = []
    failures: dict[str, int] = {}
    for division in divisions:
        directory = FIXTURE / division
        precips, pet = np.load(directory / "precips.npy"), np.load(directory / "pet.npy")
        series, deviations, failed_at = run_passes(precips, pet, awcs[division])
        if failed_at is not None:
            failures[division] = failed_at
        shipped = palmer.scpdsi(precips, pet, awcs[division], START_YEAR, *CALIBRATION)[0]
        if not np.array_equal(series[SHIPPED_PASSES], shipped, equal_nan=True):
            shipped_mismatch.append(division)
        all_series.append(np.stack(series).reshape(CAP + 1, -1))
        all_deviations.append(deviations)
        oracle.append(np.load(directory / "scpdsi.npy").reshape(-1))

    series_by_division = np.stack(all_series)  # (divisions, passes, months)
    del all_series
    deviations = np.stack(all_deviations)  # (divisions, passes, 2)
    oracle_values = np.stack(oracle)
    worst = deviations.max(axis=2)  # (divisions, passes)

    convergence: dict[str, Any] = {}
    for tolerance in TOLERANCES:
        met = worst <= tolerance
        first = np.where(met.any(axis=1), met.argmax(axis=1), -1)
        reached = first[first >= 0]
        convergence[str(tolerance)] = {
            "divisions_reached": int(reached.size),
            "median_first_pass": float(np.median(reached)) if reached.size else None,
            "max_first_pass": int(reached.max()) if reached.size else None,
            "divisions_met_at_cap": int(met[:, CAP].sum()),
            "divisions_left_after_first_meeting": int(
                sum(not row[index:].all() for row, index in zip(met, first, strict=True) if index >= 0)
            ),
            "never_reached": [divisions[i] for i in np.flatnonzero(first < 0)],
        }

    strictest = worst <= TOLERANCES[-1]
    stop = np.where(strictest.any(axis=1), strictest.argmax(axis=1), CAP)
    iterated = series_by_division[np.arange(len(divisions)), stop]
    iterated_deviations = deviations[np.arange(len(divisions)), stop]
    shipped = series_by_division[:, SHIPPED_PASSES]
    oracle_difference = difference_summary(shipped, oracle_values)

    report = {
        "divisions": len(divisions),
        "calibration_period": list(CALIBRATION),
        "pass_cap": CAP,
        "shipped_passes": SHIPPED_PASSES,
        "three_passes_differ_from_scpdsi": shipped_mismatch,
        "anchor_deviation_by_passes": {
            str(count): anchor_summary(deviations[:, count]) for count in (0, 1, 2, 3, 4, 5, 10, 20, 50, CAP)
        },
        "anchor_deviation_iterated": anchor_summary(iterated_deviations),
        "pass_that_raised_ConvergenceError": failures,
        "convergence_by_tolerance": convergence,
        "pdsi_difference_from_oracle": {
            "1_pass": difference_summary(series_by_division[:, 1], oracle_values),
            "3_passes": oracle_difference,
            "iterated": difference_summary(iterated, oracle_values),
        },
        "pdsi_difference_iterated_from_3_passes": difference_summary(iterated, shipped),
        "pdsi_difference_converged_only_from_3_passes": difference_summary(
            iterated[strictest.any(axis=1)], shipped[strictest.any(axis=1)]
        ),
    }
    print(json.dumps(report, indent=2))
    if shipped_mismatch or oracle_difference["divisions_within_atol"] != len(divisions):
        return 1
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
