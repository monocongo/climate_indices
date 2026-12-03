"""The harness slice's input through standard_precip and xclim at one position set both can honour (REFIMPL-14, issue 1616).

The slice request (``intercomparison/run.py``) names ``thom_closed_form``, which standard_precip does not have, so the
adapter refuses it. This runs the same input, division 0101 SPI-3 (``tests/fixture/palmer/``), with the aligned
configuration ``spi-gamma-ml`` of method-matrix.json (gamma, maximum likelihood with the location at 0, zeros leaving
the fit), through both adapters, and prints how far apart the two series are. It is a provenance record, not part of CI.

Run in the repository environment: ``uv run python intercomparison/adapters/standard_precip/slice_ml.py <work_dir>``,
with a new or empty directory.
Each adapter builds its own locked environment on first use (network needed).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "intercomparison"))
import contract  # noqa: E402
import run  # noqa: E402

DIVISION = "0101"
POSITIONS = {
    "accumulation": "sum",
    "scale": 3,
    "calendar_grouping": "calendar_month",
    "calibration_period": "1895/2022",
    "distribution": "gamma",
    "estimator": "ml",
    "location_offset": "fixed_0",
    "zero_handling": "mass_n0_over_n",
}


def command(name: str) -> list[str]:
    directory = run.ADAPTERS_DIR / name
    return ["uv", "run", "--locked", "--project", str(directory), "python", str(directory / "adapter.py")]


def main(work: Path) -> dict[str, object]:
    # run.run_adapter empties <work>/<adapter> first, so the directory must be new or empty
    if work.exists() and any(work.iterdir()):
        raise SystemExit(f"{work}: use a new or empty directory")
    values = np.load(ROOT / "tests" / "fixture" / "palmer" / DIVISION / "precips.npy")
    times = run.monthly_times(1895, len(values))
    request = run.write_request(
        work, study="slice-ml", unit=DIVISION, times=times, values=values, units="inch", positions=POSITIONS
    )
    results = {
        name: run.run_adapter(name, command(name), request, work / name) for name in ("xclim", "standard_precip")
    }
    series = {name: contract.read_series(work / name / "spi.csv")[1] for name in results}
    both = [(a, b) for a, b in zip(series["xclim"], series["standard_precip"], strict=True) if not math.isnan(a + b)]
    differences = [abs(a - b) for a, b in both]
    return {
        "months": len(values),
        "finite_in_both": len(both),
        "max_abs_difference": max(differences),
        "mean_abs_difference": sum(differences) / len(differences),
        "method_warnings": {
            name: contract.diff_method(POSITIONS, result["effective_method"]) for name, result in results.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(contract.path_arg(sys.argv[1])), indent=2))
