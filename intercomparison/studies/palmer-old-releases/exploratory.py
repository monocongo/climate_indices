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
# the months that each run must have: 1.0.13 and the cut reference return no 2022
MONTHS = {name: study.EXPECTED_LENGTH.get(name, study.FULL) for name in study.worker.RUNS}


def _month(k: int) -> str:
    return f"{study.worker.START_YEAR + k // 12}-{k % 12 + 1:02d}"


def _calendar(over: np.ndarray) -> dict[str, Any]:
    """Say when the marked months are: their number, the first, the last, and the number in each year."""
    months = np.nonzero(over)[1]
    years, counts = np.unique(study.worker.START_YEAR + months // 12, return_counts=True)
    return {
        "months": int(over.sum()),
        "divisions": int(over.any(axis=1).sum()),
        "first": _month(int(months.min())) if months.size else None,
        "last": _month(int(months.max())) if months.size else None,
        "by_year": {str(year): int(count) for year, count in zip(years, counts, strict=True)},
    }


def measure(series: Mapping[str, study.Series], divisions: list[str]) -> dict[str, Any]:
    """Count the divisions and months behind the differences.

    Args:
        series: Every run of the study.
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
        runs[name] = {index: series[name][index][:, :months] for index in study.INDEXES}
        for index, values in runs[name].items():
            if not np.isfinite(values).all():
                raise SystemExit(f"{name} has missing {index} values")
    main = {index: values[:, : study.MAIN] for index, values in runs["Ref"].items()}
    earlier, cut = runs["R1"], runs["Ref-2021"]
    z_changed = np.abs(earlier["zindex"] - main["zindex"]) > CHANGED
    changed = z_changed.any(axis=1)
    before = np.cumsum(z_changed, axis=1) == 0  # the months before the first Z change of a division, or all
    provisional = np.abs(main["pdsi"] - cut["pdsi"])
    against_cut = np.abs(earlier["pdsi"] - cut["pdsi"])
    result: dict[str, Any] = {
        # 3.4.1 against itself, without and with the year 2022
        "provisional_end_over_0.05": {**_calendar(provisional > 0.05), "largest": float(provisional.max())},
        "1.0.13_over_0.05": _calendar(np.abs(earlier["pdsi"] - main["pdsi"]) > 0.05),
        "1.0.13_z_changes": {"months": int(z_changed.sum()), "divisions": int(changed.sum())},
    }
    for run in ("R2", "R3"):
        result[f"{study.worker.RUNS[run][0]}_over_{study.EQUAL:g}"] = {
            index: _calendar(np.abs(runs[run][index] - runs["Ref"][index]) > study.EQUAL) for index in study.INDEXES
        }
    for limit in (0.005, 0.05):
        over = against_cut > limit
        unchanged = over.any(axis=1) & ~changed
        result[f"against_ref_2021_over_{limit:g}"] = {
            "months": int(over.sum()),
            "divisions": int(over.any(axis=1).sum()),
            "divisions_without_a_z_change": int(unchanged.sum()),
            "months_without_a_z_change": int(over[unchanged].sum()),
            "largest_without_a_z_change": float(against_cut[unchanged].max()) if unchanged.any() else None,
            "months_before_the_first_z_change": int((over & before)[changed].sum()),
            "months_from_the_first_z_change": int((over & ~before).sum()),
        }
    wrong, right = runs["U-mm"]["pdsi"], runs["U-in"]["pdsi"]
    row, column = np.unravel_index(int(np.abs(wrong).argmax()), wrong.shape)
    correlation = [float(np.corrcoef(a, b)[0, 1]) for a, b in zip(wrong, right, strict=True)]
    result["unit_error"] = {
        "largest_absolute_pdsi": {
            "millimetres": float(np.abs(wrong).max()),
            "division": divisions[int(row)],
            "month": _month(int(column)),
            "inches": float(np.abs(right).max()),
        },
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
        study.check_reference(runs, divisions)
        counts = measure(runs, divisions)
        aligned = study.alignment(runs["R1"]["zindex"][:, : study.MAIN], runs["Ref"]["zindex"][:, : study.MAIN])
        if not aligned["aligned"]:
            raise SystemExit(f"1.0.13 is not aligned with {study.REFERENCE}: {aligned}")
        document = {
            "status": "exploratory, not registered",
            "amendment": study.AMENDMENT_1_RECORD,
            "preregistration": tag,
            "repository": study._provenance.snapshot(study.ROOT),
            "runs": {
                name: {key: record[key] for key in ("python", "repository", "series_sha256")}
                for name, record in provenance.items()
            },
            **counts,
        }
        study.worker.write_json(HERE / "results/exploratory.json", document)


if __name__ == "__main__":
    main()
