"""How much of the grid's difference from nClimDiv comes from its calibration period (issue 1644, post hoc).

``docs/research/reference-papers/gridded-palmer-conus-divisions.json`` compares the gridded PDSI, averaged over each
division and calibrated on 1981-2024, with nClimDiv, which is calibrated on 1931-1990. Several inputs differ at once.
Here only the calibration period changes: the library runs on NCEI's own division inputs, on which it reproduces the
product (``matched.py``), and is calibrated on the grid's years. The measures and the months, 1981-2022, are those of
the grid comparison.

usage:
    calibration.py --inputs DIR [--results DIR] [--allow-dirty]
        DIR has NCEI's files, as for matched.py. Writes RESULTS/calibration.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import structlog

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matched  # noqa: E402
from matched import PAPER_MONTHS, START, contract, study  # noqa: E402

sys.path.insert(0, str(matched.ROOT / "scripts"))
import gridded_palmer_conus as gridded  # noqa: E402

RECORD = matched.HERE / "results/calibration.json"
GRID = matched.ROOT / "docs/research/reference-papers/gridded-palmer-conus-divisions.json"
LARGEST = 10


def against_grid(change: np.ndarray, grid: np.ndarray) -> dict[str, float]:
    """The mean difference per division from calibration alone against that of the grid."""
    slope, intercept = np.polyfit(change, grid, 1)
    return {
        "pearson_r": matched._number(np.corrcoef(change, grid)[0, 1]),
        "slope_of_grid_on_calibration": matched._number(slope),
        "intercept": matched._number(intercept),
        "median_abs_grid": matched._number(np.median(np.abs(grid))),
        "median_abs_calibration": matched._number(np.median(np.abs(change))),
        "median_abs_grid_minus_calibration": matched._number(np.median(np.abs(grid - change))),
    }


def calibration_document(archive: Path) -> dict[str, Any]:
    divisions = study.all_divisions()
    grid = json.loads(GRID.read_text())
    first, last = grid["calibration_years"]
    if grid["period"] != [f"{first}-01", f"{START + PAPER_MONTHS // 12 - 1}-12"]:
        raise SystemExit(f"{GRID}: the compared months are {grid['period']}")
    temperature, precips, product, soils = matched.load_archive(archive)
    pet, awc = matched.potential_evapotranspiration(temperature, soils[2024]), soils[2024][:, 0] + 1.0
    months = slice(12 * (first - START), PAPER_MONTHS)
    reference = product["pdsi"][:, months]
    own, changed = (
        matched.run_library(precips, pet, awc, calibration=years)["pdsi"][:, months]
        for years in ((study.CAL_FIRST, study.CAL_LAST), (first, last))
    )
    per_division = [gridded.agreement(row, target) for row, target in zip(changed, reference, strict=True)]
    means = {
        "calibration": np.array([row["mean_difference"] for row in per_division]),
        "grid": np.array([grid["per_division"]["pdsi"][d]["mean_difference"] for d in divisions]),
    }
    return {
        "schema_version": 1,
        "inputs": {name: {"path": path, "sha256": digest} for name, (path, digest) in matched.INPUTS.items()},
        "grid": {"path": str(GRID.relative_to(matched.ROOT)), "sha256": contract.sha256_file(GRID)},
        "backend": "python",
        "period": grid["period"],
        "calibration_years": [first, last],
        "max_abs_with_the_product_calibration": matched._number(np.abs(own - reference).max()),
        "summary_across_divisions": gridded._across(per_division),
        "mean_difference_against_grid": against_grid(means["calibration"], means["grid"]),
        "largest_mean_differences": {
            name: [[divisions[i], matched._number(values[i])] for i in np.argsort(-np.abs(values))[:LARGEST]]
            for name, values in means.items()
        },
        "per_division": dict(zip(divisions, per_division, strict=True)),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="PDSI on NCEI's inputs with the grid's calibration period.")
    parser.add_argument("--inputs", type=contract.path_arg, required=True, help="directory that has NCEI's files")
    parser.add_argument("--results", type=contract.path_arg, default=RECORD.parent)
    parser.add_argument("--allow-dirty", action="store_true")
    arguments = parser.parse_args(argv)
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    matched.write_record(
        arguments.results / RECORD.name,
        lambda: calibration_document(arguments.inputs),
        allow_dirty=arguments.allow_dirty,
    )


if __name__ == "__main__":
    main()
