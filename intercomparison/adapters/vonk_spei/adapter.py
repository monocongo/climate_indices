"""spei (Vonk) adapter: SPI and SPEI under the method positions spei supports (REFIMPL-14, issue 1616).

Runs in its own locked environment, never the repository's:
``uv run --locked --project intercomparison/adapters/vonk_spei python intercomparison/adapters/vonk_spei/adapter.py
run <request.json> <out_dir>``. mapping.py turns the positions into arguments and the effective method;
README.md has the table. The positions that are arguments of the call are reported from the values passed;
the others are fixed inside spei 0.8.3 and are literals in mapping.py.
"""

from __future__ import annotations

import importlib.metadata
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import scipy.stats
import spei

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402
import mapping  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402

Inputs = dict[str, tuple[list[str], list[float]]]


def compute(request: dict[str, Any], inputs: Inputs) -> dict[str, Any]:
    index = request["index"]
    kwargs, effective = mapping.standardized_call(index, request["positions"])
    units = {name: entry.get("units") for name, entry in request["inputs"].items()}
    times = mapping.check_inputs(index, {name: labels for name, (labels, _) in inputs.items()}, units)
    values = np.asarray(inputs["precip"][1])
    if index == "spei":
        values = values - np.asarray(inputs["pet"][1])  # the water budget spei takes
    series = pd.Series(values, index=pd.date_range(f"{times[0]}-01", periods=len(times), freq="MS"))
    function = spei.spi if index == "spi" else spei.spei
    kwargs["dist"] = getattr(scipy.stats, kwargs["dist"])
    notes = mapping.standardized_notes(times, series.rolling(kwargs["timescale"]).sum().tolist())
    # spei drops every window that holds a missing value, so its series is shorter than the input
    result = function(series, **kwargs).reindex(series.index)
    notes += mapping.infinite_note(int(np.isinf(result).sum()))
    effective["calibration_period"] = mapping.record_period(times)
    return {
        "version": importlib.metadata.version("spei"),
        "effective_method": effective,
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "warnings": notes,
        "series": {index: (list(times), [float(v) for v in result.to_numpy()])},
    }


if __name__ == "__main__":
    raise SystemExit(contract.run_adapter("spei", compute, sys.argv[1:], index=("spi", "spei")))
