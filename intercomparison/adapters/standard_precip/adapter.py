"""standard_precip adapter: SPI and SPEI under the method positions standard_precip supports (REFIMPL-14, issue 1616).

Runs in its own locked environment, never the repository's:
``uv run --locked --project intercomparison/adapters/standard_precip python
intercomparison/adapters/standard_precip/adapter.py run <request.json> <out_dir>``. mapping.py turns the
positions into arguments and the effective method; README.md has the table. The positions that are
arguments of the call are reported from the values passed; the others are fixed inside standard_precip 2.0.0
and are literals in mapping.py.
"""

from __future__ import annotations

import importlib.metadata
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
from standard_precip.spei import SPEI
from standard_precip.spi import SPI

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402
import mapping  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402

Inputs = dict[str, tuple[list[str], list[float]]]


def compute(request: dict[str, Any], inputs: Inputs) -> dict[str, Any]:
    index = request["index"]
    units = {name: entry.get("units") for name, entry in request["inputs"].items()}
    times = mapping.check_inputs(index, {name: labels for name, (labels, _) in inputs.items()}, units)
    kwargs, effective = mapping.standardized_call(index, request["positions"], times)
    values = np.asarray(inputs["precip"][1])
    if index == "spei":
        values = values - np.asarray(inputs["pet"][1])  # the water balance standard_precip takes as its one column
    frame = pd.DataFrame({"date": pd.date_range(f"{times[0]}-01", periods=len(times), freq="MS"), "x": values})
    calculate = (SPI if index == "spi" else SPEI)().calculate
    # the index is the last column: after the date, the input and (for a scale above 1) the accumulation
    scored = calculate(frame, "date", "x", **kwargs)
    result = scored.iloc[:, -1]
    # the accumulation is the column before the index: the input itself at scale 1
    unscored = int((scored.iloc[:, -2].notna() & result.isna()).sum())
    return {
        "version": importlib.metadata.version("standard-precip"),
        "effective_method": effective,
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "lmoments3": importlib.metadata.version("lmoments3"),
        },
        "warnings": [*mapping.standardized_notes(index, effective["distribution"]), *mapping.unscored_note(unscored)],
        "series": {index: (list(times), [float(v) for v in result.to_numpy()])},
    }


if __name__ == "__main__":
    raise SystemExit(contract.run_adapter("standard_precip", compute, sys.argv[1:], index=("spi", "spei")))
