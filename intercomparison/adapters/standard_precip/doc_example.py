"""The README call of standard_precip, run as written and through the adapter (REFIMPL-14, issue 1616).

The README of standard-precip 2.0.0 shows ``spi.calculate(rainfall_data, "date", "TotalPrecipitation",
baseline_start=1961, baseline_end=1990)`` with the defaults of ``calculate`` (``freq="M"``, ``scale=1``,
``fit_type="lmom"``, ``dist_type="gam"``) on a frame it does not ship. This script builds that frame from the
monthly De Bilt totals of spei's example notebook (README.md of this directory), repeats the call, then runs the
adapter on the same series with the positions the call amounts to, and prints a JSON summary. The notebook's own
call (``fit_type="mle"``, ``scale=3``) is run the same way. It is a provenance record, not part of CI: the data is
not committed.

``uv run --locked --project intercomparison/adapters/standard_precip python
intercomparison/adapters/standard_precip/doc_example.py <DEBILT.csv>``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from standard_precip.spi import SPI

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import adapter  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402


def compare(frame: pd.DataFrame, column: str, documented: pd.Series, positions: dict[str, object]) -> dict[str, object]:
    labels = [f"{t:%Y-%m}" for t in frame["date"]]
    request = {"index": "spi", "positions": positions, "inputs": {"precip": {"units": "mm"}}}
    times, series = adapter.compute(request, {"precip": (labels, frame[column].to_list())})["series"]["spi"]
    through = pd.Series(series, index=times)
    direct = pd.Series(documented.to_numpy(), index=labels)
    return {
        "finite": int(direct.notna().sum()),
        "same_nan_pattern": bool((direct.isna() == through.isna()).all()),
        "max_abs_difference": float((direct - through).abs().max()),
    }


def main(data: Path) -> dict[str, object]:
    daily = pd.read_csv(data, index_col=0, parse_dates=True)["Prec [m/d] 260_DEBILT"].multiply(1e3)
    monthly = daily.resample("ME").sum().rename("TotalPrecipitation").rename_axis("date").reset_index()
    spi = SPI()
    readme = spi.calculate(monthly, "date", "TotalPrecipitation", baseline_start=1961, baseline_end=1990)
    notebook = spi.calculate(
        monthly, date_col="date", precip_cols="TotalPrecipitation", freq="M", scale=3, fit_type="mle", dist_type="gam"
    )
    return {
        "months": len(monthly),
        "readme_call": compare(
            monthly,
            "TotalPrecipitation",
            readme.iloc[:, -1],
            {"scale": 1, "distribution": "gamma", "estimator": "ub_pwm", "calibration_period": "1961/1990"},
        ),
        "notebook_call": compare(
            monthly,
            "TotalPrecipitation",
            notebook.iloc[:, -1],
            {"scale": 3, "distribution": "gamma", "estimator": "ml"},
        ),
    }


if __name__ == "__main__":
    print(json.dumps(main(contract.path_arg(sys.argv[1])), indent=2))
