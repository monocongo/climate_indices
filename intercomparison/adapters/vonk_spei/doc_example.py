"""The SPI-3 call of spei's own example notebook, run as written and through the adapter (REFIMPL-14, issue 1616).

``example04_package_comparison.ipynb`` (spei v0.8.3) builds monthly totals of De Bilt precipitation and calls
``si.spi(prec_rsum, dist=scs.gamma, prob_zero=True, timescale=3, fit_freq="ME")``. This script repeats that
call on the same data, then runs the adapter on the same series with the positions that call amounts to, and
prints a JSON summary. It is a provenance record, not part of CI: the data is not committed (README.md).

``uv run --locked --project intercomparison/adapters/vonk_spei python intercomparison/adapters/vonk_spei/doc_example.py
<DEBILT.csv> [<work_dir>]``. With a work directory the script also writes the monthly totals and a request that
other adapters can run on the same input.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import scipy.stats as scs
import spei as si

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import adapter  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402

POSITIONS = {"scale": 3, "distribution": "gamma", "zero_handling": "mass_n0_over_n"}


def main(data: Path, work: Path | None) -> dict[str, object]:
    # notebook cells 3 and 4: metres per day to millimetres, then monthly sums
    frame = pd.read_csv(data, index_col=0, parse_dates=True)
    prec_rsum = frame["Prec [m/d] 260_DEBILT"].multiply(1e3).resample("ME").sum()
    documented = si.spi(prec_rsum, dist=scs.gamma, prob_zero=True, timescale=3, fit_freq="ME")  # notebook cell 6

    labels = [f"{t:%Y-%m}" for t in prec_rsum.index]
    values = prec_rsum.to_list()
    request = {"index": "spi", "positions": POSITIONS, "inputs": {"precip": {"units": "mm"}}}
    result = adapter.compute(request, {"precip": (labels, values)})
    times, series = result["series"]["spi"]
    through = pd.Series(series, index=times).dropna()
    direct = pd.Series(documented.to_numpy(), index=[f"{t:%Y-%m}" for t in documented.index])
    if work is not None:
        work.mkdir(parents=True, exist_ok=True)
        digest = contract.write_series(work / "precip.csv", labels, values)
        contract.write_json(
            work / "request.json",
            {
                "schema_version": contract.SCHEMA_VERSION,
                "study": "debilt-notebook",
                "unit": "De Bilt",
                "index": "spi",
                "positions": {
                    **POSITIONS,
                    "estimator": "ml",
                    "calibration_period": f"{labels[0][:4]}/{labels[-1][:4]}",
                },
                "inputs": {"precip": {"path": "precip.csv", "sha256": digest, "units": "mm"}},
            },
        )
    return {
        "months": len(labels),
        "documented_finite": int(direct.notna().sum()),
        "adapter_finite": int(through.notna().sum()),
        "same_months": bool(direct.index.equals(through.index)),
        "max_abs_difference": float((direct - through).abs().max()),
        "spei": result["version"],
    }


if __name__ == "__main__":
    work = contract.path_arg(sys.argv[2]) if len(sys.argv) > 2 else None
    print(json.dumps(main(contract.path_arg(sys.argv[1]), work), indent=2))
