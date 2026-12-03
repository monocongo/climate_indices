"""The notebook's comparison of spei with standard_precip on De Bilt, through both adapters (REFIMPL-14, issue 1616).

spei's ``example04_package_comparison.ipynb`` computes SPI-3 of monthly De Bilt precipitation with spei
(``prob_zero=True``) and with standard_precip (``fit_type="mle"``, ``dist_type="gam"``) and plots the difference
over 1996 to 1999 with the remark "Difference is very small". This runs both adapters on the same monthly totals
and prints the agreement over the months both report. It is a provenance record, not part of CI: the data is not
committed (README.md).

Run in the repository environment, with a new or empty work directory:
``uv run python intercomparison/adapters/vonk_spei/debilt_comparison.py <DEBILT.csv> <work_dir>``. Each adapter builds
its own locked environment on first use (network needed).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "intercomparison"))
import contract  # noqa: E402
import metrics  # noqa: E402
import run  # noqa: E402

# the notebook's two calls as positions: gamma, maximum likelihood, the zero mass on, whole record
POSITIONS = {"scale": 3, "distribution": "gamma", "estimator": "ml", "zero_handling": "mass_n0_over_n"}
ADAPTERS = {"spei": "vonk_spei", "standard_precip": "standard_precip"}


def command(directory: str) -> list[str]:
    path = run.ADAPTERS_DIR / directory
    return ["uv", "run", "--locked", "--project", str(path), "python", str(path / "adapter.py")]


def main(data: Path, work: Path) -> dict[str, object]:
    # run.run_adapter empties <work>/<adapter> first, so the directory must be new or empty
    if work.exists() and any(work.iterdir()):
        raise SystemExit(f"{work}: use a new or empty directory")
    totals = pd.read_csv(data, index_col=0, parse_dates=True)["Prec [m/d] 260_DEBILT"].multiply(1e3)
    monthly = totals.resample("ME").sum()  # the notebook's cells 3 and 4
    labels = [f"{t:%Y-%m}" for t in monthly.index]
    request = run.write_request(
        work,
        study="debilt-notebook",
        unit="De Bilt",
        times=labels,
        values=monthly.to_numpy(),
        units="mm",
        positions=POSITIONS,
    )
    for name, directory in ADAPTERS.items():
        run.run_adapter(name, command(directory), request, work / name)
    a, b = (np.asarray(contract.read_series(work / name / "spi.csv")[1]) for name in ADAPTERS)
    both = np.isfinite(a) & np.isfinite(b)
    difference = np.abs(a - b)[both]
    calendar = np.array([int(label[5:7]) for label in labels])[both]
    worst = int(np.argmax(difference))
    return {
        **metrics.pair_agreement(a, b),
        "share_above_0.5": float((difference > 0.5).mean()),
        "worst_month": labels_at(labels, both, worst),
        "mae_by_calendar_month": {int(m): round(float(difference[calendar == m].mean()), 2) for m in range(1, 13)},
    }


def labels_at(labels: list[str], mask: np.ndarray, position: int) -> str:
    """The label of the ``position``-th element among the months the mask keeps."""
    return [label for label, keep in zip(labels, mask, strict=True) if keep][position]


if __name__ == "__main__":
    print(json.dumps(main(contract.path_arg(sys.argv[1]), contract.path_arg(sys.argv[2])), indent=2))
