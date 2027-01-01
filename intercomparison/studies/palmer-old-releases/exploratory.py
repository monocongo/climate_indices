"""Exploratory, not registered: the PDSI differences of release 1.0.13 and the unit error (issue 2047).

It reads the runs of releases 3.4.1 and 1.0.13 that ``study.py --amendment-1`` leaves in
``work/amendment-1/`` and writes ``results/exploratory.json``:

    uv run python intercomparison/studies/palmer-old-releases/exploratory.py
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import study  # noqa: E402

CHANGED = 1e-6  # far above rounding (1e-14) and below the smallest known change of the Z-Index (0.0044)
MONTHS = {"R1": study.MAIN, "Ref": study.MAIN, "Ref-2021": study.MAIN, "U-mm": study.FULL, "U-in": study.FULL}


def measure(series: Mapping[str, study.Series], divisions: list[str]) -> dict[str, Any]:
    """Count the divisions and months behind the PDSI differences.

    Args:
        series: The runs R1, Ref, Ref-2021, U-mm and U-in.
        divisions: The division of each row.

    Returns:
        The counts, by comparison and limit.

    Raises:
        SystemExit: If a run is absent or has missing values, for example from a division that failed.
    """
    runs: dict[str, study.Series] = {}
    for name, months in MONTHS.items():
        if name not in series:
            raise SystemExit(f"{name} is absent")
        runs[name] = {index: series[name][index][:, :months] for index in ("pdsi", "zindex")}
        for index, values in runs[name].items():
            if not np.isfinite(values).all():
                raise SystemExit(f"{name} has missing {index} values")
    earlier, reference, cut = runs["R1"], runs["Ref"], runs["Ref-2021"]
    z_changed = (np.abs(earlier["zindex"] - reference["zindex"]) > CHANGED).any(axis=1)
    against_cut = np.abs(earlier["pdsi"] - cut["pdsi"])
    result: dict[str, Any] = {
        "provisional_end": {  # 3.4.1 against itself, without and with the year 2022
            "months_over_0.05": int((np.abs(reference["pdsi"] - cut["pdsi"]) > 0.05).sum()),
            "divisions_over_0.05": int((np.abs(reference["pdsi"] - cut["pdsi"]) > 0.05).any(axis=1).sum()),
            "largest": float(np.abs(reference["pdsi"] - cut["pdsi"]).max()),
        }
    }
    for limit in (0.005, 0.05):
        over = against_cut > limit
        unchanged = over.any(axis=1) & ~z_changed
        result[f"against_ref_2021_over_{limit:g}"] = {
            "months": int(over.sum()),
            "divisions": int(over.any(axis=1).sum()),
            "divisions_without_a_z_change": int(unchanged.sum()),
            "months_without_a_z_change": int(over[unchanged].sum()),
            "largest_without_a_z_change": float(against_cut[unchanged].max()) if unchanged.any() else None,
        }
    wrong, right = runs["U-mm"]["pdsi"], runs["U-in"]["pdsi"]
    correlation = [float(np.corrcoef(a, b)[0, 1]) for a, b in zip(wrong, right, strict=True)]
    result["unit_error"] = {
        "largest_absolute_pdsi": {"millimetres": float(np.abs(wrong).max()), "inches": float(np.abs(right).max())},
        "divisions_with_absolute_pdsi_over_20": np.array(divisions)[np.abs(wrong).max(axis=1) > 20].tolist(),
        "months_at_or_below_minus_2": {"millimetres": int((wrong <= -2).sum()), "inches": int((right <= -2).sum())},
        "correlation_per_division": {
            "median": float(np.median(correlation)),
            "smallest": min(correlation),
            "largest": max(correlation),
        },
    }
    return result


def main() -> None:
    """Measure the runs of amendment 1, after the same checks as the scoring."""
    work = HERE / "work/amendment-1"
    divisions = study.load_inputs()[0]
    with study.exclusive(work):
        tag = study._provenance.preregistration(study.ROOT, study.TAG)
        runs, provenance, _ = study.load_runs(work, divisions, tag)
        study.check_python(provenance, study.AMENDMENT_1)
        study.worker.write_json(HERE / "results/exploratory.json", measure(runs, divisions))


if __name__ == "__main__":
    main()
