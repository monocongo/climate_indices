"""Climate Engine provider adapter: ``timeseries/standard_index`` at points (REFIMPL-15, issue 1617).

Runs in the repository environment: ``uv run --extra earthengine python
intercomparison/adapters/climate_engine_adapter.py run <request.json> <out_dir>``. The request's
``inputs`` are empty: the provider holds the data. Positions: ``accumulation_days``, ``points``
(``[[longitude, latitude], ...]``), ``calibration_years``, ``comparison_years``, ``distribution``
(``nonparametric``) and ``request_cap``, the most HTTP requests this run may send (0 reads the cache
only). One output per point, ``<index>_p<n>`` in request order, holds the series at the dates the
provider returned; pairing it with other dates is the study's decision.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402
import providers  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402

INDICES = ("spi", "spei", "eddi")
# only these are echoed: an unknown position must show up as not applied (contract.diff_method)
POSITIONS = ("accumulation_days", "points", "calibration_years", "comparison_years", "distribution", "request_cap")


def _count(positions: dict[str, Any], name: str, minimum: int) -> int:
    value = positions.get(name)
    if type(value) is not int or value < minimum:
        raise contract.ContractError(f"{name}: expected an integer of at least {minimum}, not {value!r}")
    return value


def _years(positions: dict[str, Any], name: str) -> tuple[int, int]:
    value = positions.get(name)
    if not (
        isinstance(value, list) and len(value) == 2 and all(type(y) is int for y in value) and value[0] <= value[1]
    ):
        raise contract.ContractError(f"{name}: expected [first year, last year], not {value!r}")
    return value[0], value[1]


def compute(request: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    if inputs:
        raise contract.ContractError(
            f"inputs: this adapter reads the provider's data; expected {{}}, not {sorted(inputs)}"
        )
    index, positions = request["index"], request["positions"]
    if positions.get("distribution") != "nonparametric":
        raise contract.ContractError("distribution: this adapter requests 'nonparametric' only")
    points = providers.parse_points(positions.get("points"))
    plan = providers.plan_requests(
        (index,),
        (_count(positions, "accumulation_days", 1),),
        points,
        calibration_years=_years(positions, "calibration_years"),
        comparison_years=_years(positions, "comparison_years"),
    )
    providers.fetch_requests(plan, _count(positions, "request_cap", 0))
    series: dict[tuple[float, float], Any] = {}
    fetched = []
    for planned in plan:
        answered, when = providers.cached_points(planned)
        series.update(answered)
        fetched.append(when)
    ordered = {point: series[point] for point in points}
    return {
        # the provider publishes no version: the fetch time of the oldest response is what dates the values
        "version": f"live, fetched {min(fetched)}",
        "effective_method": {
            **{name: positions[name] for name in POSITIONS},
            "endpoint": providers.pilot.CE_ENDPOINT,
            "dataset": plan[0].body["dataset"],
            "area_reducer": plan[0].body["area_reducer"],
            "request_hashes": [planned.path.stem for planned in plan],
            "values_sha256": providers.values_sha256(ordered),
        },
        "software": {"python": sys.version.split()[0], "numpy": np.__version__},
        "series": {
            f"{index}_p{n}": (list(values.index.strftime("%Y-%m-%d")), values.tolist())
            for n, values in enumerate(ordered.values())
        },
    }


def main(argv: list[str]) -> int:
    return contract.run_adapter("climate_engine", compute, argv, index=INDICES, needs_inputs=False)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
