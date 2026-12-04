"""Earth Engine provider adapter: ``GRIDMET/DROUGHT`` and its gridMET inputs through ``xee`` (REFIMPL-15, issue 1617).

Runs in the repository environment: ``uv run --extra earthengine python
intercomparison/adapters/gridmet_drought_adapter.py run <request.json> <out_dir>``. The request's
``inputs`` are empty: the provider holds the data. Positions: ``scale`` (months: 1, 3, 6 or 12),
``bbox`` (``[west, south, east, north]``, the region read), ``points`` (inside it, each read at its
nearest grid cell) and ``pentad_shift_days`` (0 to 4; 0 is the pilot's rule, the last pentad stamped
on or before each month end). Outputs per point ``n``: ``drought_p<n>``, the product at one pentad a
month, and the monthly totals ``precipitation_p<n>``, ``reference_et_p<n>`` and ``alfalfa_et_p<n>``
in mm; all are labelled by month end. A study that needs whole fields calls
:func:`providers.read_gridmet_inputs` and :func:`providers.read_drought_reference`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402
import providers  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402

pilot = providers.pilot
INDICES = ("spi", "spei", "eddi")
# only these are echoed: an unknown position must show up as not applied (contract.diff_method)
POSITIONS = ("scale", "bbox", "points", "pentad_shift_days")
MAX_PENTAD_SHIFT_DAYS = 4  # a pentad stamp is at most this far from the other end of its window


def _region(positions: dict[str, Any]) -> tuple[list[float], list[tuple[float, float]]]:
    bbox = positions.get("bbox")
    try:
        west, south, east, north = (float(v) for v in bbox)  # type: ignore[union-attr]
    except (TypeError, ValueError) as error:
        raise contract.ContractError(f"bbox: expected [west, south, east, north], not {bbox!r}") from error
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise contract.ContractError(f"bbox: {bbox!r} is empty or not in degrees")
    points = providers.parse_points(positions.get("points"))
    # the nearest cell of a point outside the region would be an edge cell, silently somewhere else
    if not all(west <= x <= east and south <= y <= north for x, y in points):
        raise contract.ContractError(f"points: every point must lie inside bbox {bbox!r}")
    return [west, south, east, north], points


def compute(request: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    if inputs:
        raise contract.ContractError(
            f"inputs: this adapter reads the provider's data; expected {{}}, not {sorted(inputs)}"
        )
    index, positions = request["index"], request["positions"]
    scale, shift = positions.get("scale"), positions.get("pentad_shift_days")
    if type(scale) is not int or scale not in pilot.SCALES:
        raise contract.ContractError(f"scale: expected one of {sorted(pilot.SCALES)} months, not {scale!r}")
    if type(shift) is not int or not 0 <= shift <= MAX_PENTAD_SHIFT_DAYS:
        raise contract.ContractError(f"pentad_shift_days: expected 0 to {MAX_PENTAD_SHIFT_DAYS}, not {shift!r}")
    bbox, points = _region(positions)
    band = f"{index}{pilot.SCALES[scale]}"
    daily, daily_meta = providers.read_gridmet_inputs(bbox)
    drought, drought_meta = providers.read_drought_reference(bbox, shift)
    series: dict[str, tuple[list[str], list[float]]] = {}
    cells = []
    for n, (longitude, latitude) in enumerate(points):
        monthly = daily.sel(x=longitude, y=latitude, method="nearest")
        product = drought[band].sel(x=longitude, y=latitude, method="nearest")
        cells.append([float(monthly["x"]), float(monthly["y"])])
        series[f"drought_p{n}"] = _series(product)
        for name in ("precipitation", "reference_et", "alfalfa_et"):
            series[f"{name}_p{n}"] = _series(monthly[name])
    return {
        "version": drought_meta["revision"],
        "effective_method": {
            **{name: positions[name] for name in POSITIONS},
            "provider_band": band,
            "distribution": "nonparametric",
            "calibration_years": list(pilot.CALIBRATION_YEARS),
            "grid_cells": cells,
            "collections": {pilot.DAILY_COLLECTION: daily_meta, pilot.DROUGHT_COLLECTION: drought_meta},
        },
        "software": {"python": sys.version.split()[0], "numpy": np.__version__, "xarray": xr.__version__},
        "series": series,
    }


def _series(values: xr.DataArray) -> tuple[list[str], list[float]]:
    return [str(day) for day in values["time"].values.astype("datetime64[D]")], values.values.astype("float64").tolist()


def main(argv: list[str]) -> int:
    return contract.run_adapter("gridmet_drought", compute, argv, index=INDICES, needs_inputs=False)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
