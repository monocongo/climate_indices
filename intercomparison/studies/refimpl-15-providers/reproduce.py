"""Reproduce the pilot's reference A and B metrics through the provider adapters (REFIMPL-15, issue 1617).

Run: ``uv run --extra earthengine python intercomparison/studies/refimpl-15-providers/reproduce.py``.
The first run reads Earth Engine and spends 24 Climate Engine requests (``--request-cap``); later
runs read the cache and need no credential. Reference A is pooled over the pilot's bounding box and
reference B is read at its three points, as committed in
``docs/research/earthengine-pilot-results/pilot-metrics.json``. The comparison writes
``reproduction.json`` beside this file (derived figures only) and exits 1 on a difference above
:data:`TOLERANCE`. Nothing is tuned to close one: both products are live, and the recorded input
SHA-256 says whether the values read are the pilot's.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402
import providers  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402

pilot = providers.pilot
climate_engine_adapter = providers.load_by_path(
    "climate_engine_adapter", _HERE.parents[1] / "adapters" / "climate_engine_adapter.py"
)
PUBLISHED = _HERE.parents[2] / "docs" / "research" / "earthengine-pilot-results" / pilot.METRICS_FILENAME
INDICES = ("spi", "spei", "eddi")
TOLERANCE = 1e-10  # the pilot's own control tolerance (CONTROL_TOLERANCE)


def differences(got: Mapping[str, Any], published: Mapping[str, Any]) -> dict[str, float]:
    """``|got - published|`` for every published figure; infinite when one side is missing or alone NaN."""
    found = {}
    for name, expected in published.items():
        value = got.get(name)
        if value is None:
            found[name] = math.inf
        elif math.isnan(value) or math.isnan(expected):
            found[name] = 0.0 if math.isnan(value) and math.isnan(expected) else math.inf
        else:
            found[name] = abs(value - expected)
    return found


def summarize(label: str, found: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    flat = {f"{key} {name}": delta for key, row in found.items() for name, delta in row.items()}
    over = {name: delta for name, delta in flat.items() if math.isnan(delta) or delta > TOLERANCE}
    worst = max(flat.values(), default=math.inf)
    print(f"reference {label}: {len(flat)} figures, {len(over)} over {TOLERANCE:g}, largest difference {worst:.3g}")
    for name, delta in sorted(over.items(), key=lambda item: -item[1])[:10]:
        print(f"  {name}: {delta:.3g}")
    return {
        "figures": len(flat),
        "over_tolerance": len(over),
        "largest_difference": worst if math.isfinite(worst) else None,
        "reproduced": bool(flat) and not over,
    }


def climate_engine_points(index: str, days: int, work: Path) -> list[pd.Series]:
    """One index and accumulation at the pilot's points, through the adapter, from the cache alone."""
    directory = work / f"{index}_{days}"
    directory.mkdir(parents=True, exist_ok=True)
    contract.write_json(
        directory / "request.json",
        {
            "schema_version": contract.SCHEMA_VERSION,
            "study": _HERE.name,
            "unit": "pilot-points",
            "index": index,
            "positions": {
                "accumulation_days": days,
                "points": [list(point) for point in pilot.CE_POINTS],
                "calibration_years": list(pilot.CALIBRATION_YEARS),
                "comparison_years": list(pilot.COMPARISON_YEARS),
                "distribution": "nonparametric",
                "request_cap": 0,
            },
            "inputs": {},
        },
    )
    out = directory / "out"
    climate_engine_adapter.main(["run", str(directory / "request.json"), str(out)])
    result = contract.read_result(out / "result.json")
    series = []
    for n in range(len(pilot.CE_POINTS)):
        times, values = contract.read_entry_series(out, result["outputs"][f"{index}_p{n}"], f"point {n}")
        series.append(pd.Series(values, index=pd.to_datetime(times)))
    return series


def reference_b(ours: Mapping[str, Any], published: Mapping[str, Any], work: Path) -> dict[str, dict[str, float]]:
    """Differences from the committed pooled and per-point figures of reference B."""
    months = pilot.month_ends(*pilot.COMPARISON_YEARS)
    window = pd.DatetimeIndex([month.last_day for month in months])
    found = {}
    for scale in pilot.SCALES:
        for index in INDICES:
            key = f"{index}_{scale}"
            mine, theirs = [], []
            series = climate_engine_points(index, pilot.SCALE_DAYS[scale], work)
            for (longitude, latitude), answered in zip(pilot.CE_POINTS, series, strict=True):
                cell = ours[key].sel(x=longitude, y=latitude, method="nearest")
                mine.append(np.asarray(cell.sel(time=window).values, dtype="float64"))
                theirs.append(pilot.sample_at_month_ends(answered, months))
                point = f"{longitude},{latitude}"
                got = pilot.comparison_metrics(mine[-1], theirs[-1])
                found[f"{key} {point}"] = differences(got, published["detail"][key]["points"][point])
            pooled = pilot.comparison_metrics(np.concatenate(mine), np.concatenate(theirs))
            found[f"{key} pooled"] = differences(pooled, published["metrics"][key])
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce the pilot metrics through the provider adapters")
    parser.add_argument("--request-cap", type=int, default=30, help="most Climate Engine HTTP requests to send")
    parser.add_argument(
        "--spi-spei-position",
        choices=("sei", "tukey"),
        default="sei",
        help="our SPI/SPEI plotting position; only sei is the pilot's, so tukey prints reference A biases only",
    )
    arguments = parser.parse_args(argv)
    pilot.quiet_library_logs()
    published = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    as_pilot = arguments.spi_spei_position == "sei"
    plan = providers.plan_requests(INDICES, [pilot.SCALE_DAYS[scale] for scale in pilot.SCALES], pilot.CE_POINTS)
    if as_pilot:
        providers.check_budget(plan, arguments.request_cap)  # refuse before anything is read

    daily, daily_meta = providers.read_gridmet_inputs(pilot.PILOT_BBOX)
    drought, drought_meta = providers.read_drought_reference(pilot.PILOT_BBOX)
    ours = pilot.compute_indices(daily, arguments.spi_spei_position)
    metrics_a, _ = pilot.compare(ours, drought)
    if not as_pilot:
        for scale in pilot.SCALES:
            for index in ("spi", "spei"):
                print(f"{index}_{scale} A: bias {metrics_a[f'{index}_{scale}']['bias']:+.4f}")
        return 0

    attempts = providers.fetch_requests(plan, arguments.request_cap)
    work = _HERE / "work"
    found_a = {key: differences(metrics_a.get(key, {}), row) for key, row in published["reference_a"].items()}
    found_b = reference_b(ours, published["reference_b"], work)
    collections = published["collections"]
    requests = []
    for request in plan:
        series, fetched = providers.cached_points(request)
        requests.append(
            {
                "variable": request.variable,
                "accumulation_days": int(request.body["accumulation"]),
                "points": [list(point) for point in request.points],
                "request_sha256": request.path.stem,
                "values_sha256": providers.values_sha256(series),
                "fetched_utc": fetched,
            }
        )
    report = {
        "created_utc": datetime.now(UTC).isoformat(),
        "tolerance": TOLERANCE,
        "software": pilot.software_identity(),
        "reference_a": summarize("A", found_a),
        "reference_b": summarize("B", found_b),
        "earth_engine": {
            "daily": {
                "revision": daily_meta["revision"],
                "values_sha256": daily_meta["values_sha256"],
                "same_values_as_pilot": daily_meta["values_sha256"] == collections["daily_input_sha256"],
            },
            "drought": {
                "revision": drought_meta["revision"],
                "values_sha256": drought_meta["values_sha256"],
                "same_values_as_pilot": drought_meta["values_sha256"] == collections["drought_input_sha256"],
            },
        },
        "climate_engine": {
            "attempts_this_run": attempts,
            "requests": requests,
        },
    }
    contract.write_json(_HERE / "reproduction.json", report)
    for name, entry in report["earth_engine"].items():
        print(f"{name} values read are {'' if entry['same_values_as_pilot'] else 'NOT '}the pilot's")
    return 0 if report["reference_a"]["reproduced"] and report["reference_b"]["reproduced"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
