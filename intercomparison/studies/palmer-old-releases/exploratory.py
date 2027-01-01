"""Exploratory, not registered: the PDSI differences of release 1.0.13 and the unit error (issue 2047).

It reads the runs of releases 3.4.1 and 1.0.13 that ``study.py --amendment-1`` leaves in
``work/amendment-1/`` and writes ``results/exploratory.json``:

    uv run python intercomparison/studies/palmer-old-releases/exploratory.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = 1524
CHANGED = 1e-6  # far above rounding (1e-14) and below the smallest known change of the Z-Index (0.0044)


def measure(work: Path) -> dict[str, Any]:
    """Count the divisions and months behind the PDSI differences.

    Args:
        work: The directory with the runs R1, Ref, Ref-2021, U-mm and U-in.

    Returns:
        The counts, by comparison and limit.
    """
    runs = {}
    for name in ("R1", "Ref", "Ref-2021"):
        with np.load(work / name / "series.npz") as data:
            runs[name] = {index: data[index][:, :MAIN] for index in ("pdsi", "zindex")}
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
    with np.load(work / "U-mm" / "series.npz") as mm, np.load(work / "U-in" / "series.npz") as inch:
        wrong, right, names = mm["pdsi"], inch["pdsi"], mm["divisions"]
    correlation = [float(np.corrcoef(a, b)[0, 1]) for a, b in zip(wrong, right, strict=True)]
    result["unit_error"] = {
        "largest_absolute_pdsi": {"millimetres": float(np.abs(wrong).max()), "inches": float(np.abs(right).max())},
        "divisions_with_absolute_pdsi_over_20": names[np.abs(wrong).max(axis=1) > 20].tolist(),
        "months_at_or_below_minus_2": {"millimetres": int((wrong <= -2).sum()), "inches": int((right <= -2).sum())},
        "correlation_per_division": {
            "median": float(np.median(correlation)),
            "smallest": min(correlation),
            "largest": max(correlation),
        },
    }
    return result


if __name__ == "__main__":
    target = HERE / "results" / "exploratory.json"
    target.write_text(json.dumps(measure(HERE / "work/amendment-1"), indent=2) + "\n", encoding="utf-8")
    print(target.read_text(encoding="utf-8"))
