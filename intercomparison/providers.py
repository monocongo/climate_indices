"""Provider access of the intercomparison harness (REFIMPL-15, issue 1617).

Earth Engine ``GRIDMET/DROUGHT`` and gridMET through ``xee``, and the Climate Engine
``timeseries/standard_index`` endpoint, with a call budget and a local cache. The data access itself
is the pilot's (``scripts/earthengine_climate_engine_pilot.py``), so a cached read is what the pilot
read. Access, units and terms: ``docs/earthengine-climate-engine.md``.

The cache is keyed by the SHA-256 of the request, never holds a credential, and is git-ignored. The
products are live: a cached value stays as first read until its file is deleted.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import http.client
import importlib.util
import io
import json
import os
import sys
import tempfile
import urllib.error
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn

import numpy as np
import pandas as pd
import xarray as xr

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402


def load_by_path(name: str, path: Path) -> ModuleType:
    """Load a script as a module without putting its directory on ``sys.path``.

    A directory there makes its subdirectories importable: ``adapters/xclim/`` would answer ``import xclim``.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pilot = load_by_path(
    "earthengine_climate_engine_pilot", _HERE.parent / "scripts" / "earthengine_climate_engine_pilot.py"
)
CACHE_DIR = _HERE / "cache"
# Measured on the live endpoint (issue 1570): three coordinates return HTTP 500, and one request
# of one variable and accumulation takes this many seconds.
MAX_COORDINATES = 2
SECONDS_PER_REQUEST = (93, 129)

Point = tuple[float, float]


class BudgetExceededError(RuntimeError):
    """A Climate Engine run needs more requests than its stated cap allows."""


@dataclass(frozen=True)
class PlannedRequest:
    """One ``standard_index`` request and the file that caches its response."""

    variable: str
    points: tuple[Point, ...]
    body: dict[str, Any]
    path: Path


def request_hash(document: Mapping[str, Any]) -> str:
    """SHA-256 of a request's canonical JSON."""
    text = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def plan_requests(
    variables: Sequence[str],
    accumulation_days: Sequence[int],
    points: Sequence[Point],
    *,
    calibration_years: tuple[int, int] = pilot.CALIBRATION_YEARS,
    comparison_years: tuple[int, int] = pilot.COMPARISON_YEARS,
) -> list[PlannedRequest]:
    """One request per variable, accumulation and batch of at most :data:`MAX_COORDINATES` points."""
    plan = []
    for variable in variables:
        for days in accumulation_days:
            for start in range(0, len(points), MAX_COORDINATES):
                batch = tuple(points[start : start + MAX_COORDINATES])
                body = pilot.standard_index_body(variable, days, batch, calibration_years, comparison_years)
                name = request_hash({"endpoint": pilot.CE_ENDPOINT, "body": body})
                plan.append(PlannedRequest(variable, batch, body, CACHE_DIR / "climate_engine" / f"{name}.json"))
    return plan


def check_budget(plan: Sequence[PlannedRequest], cap: int) -> list[PlannedRequest]:
    """Print the call budget, refuse a plan over ``cap``, and return the requests still to send."""
    pending = [request for request in plan if not request.path.exists()]
    low, high = (len(pending) * seconds / 60 for seconds in SECONDS_PER_REQUEST)
    print(
        f"Climate Engine plan: {len(plan)} requests, {len(plan) - len(pending)} cached, "
        f"{len(pending)} to send (cap {cap}), about {low:.0f}-{high:.0f} minutes",
        file=sys.stderr,
    )
    if len(pending) > cap:
        raise BudgetExceededError(f"the plan needs {len(pending)} requests, over the cap of {cap}")
    return pending


def _raise_attempt_failure(error: Exception, sent: int, cap: int) -> NoReturn:
    """Re-raise a failed attempt, as a budget error when the pilot would retry past the cap."""
    # the pilot would wait to retry a request the cap no longer allows
    status = error.code if isinstance(error, urllib.error.HTTPError) else None
    if sent < cap or (status is not None and not pilot._retryable(status)):
        raise error
    failure = f"HTTP {status}" if status is not None else type(error).__name__
    raise BudgetExceededError(f"{failure} on the last request the cap of {cap} allows") from None


def _attempt_cap(cap: int) -> tuple[Callable[[Any, float], Any], Callable[[], int]]:
    """Return a request opener and attempt count specific to this fetch."""
    sent = 0

    def counted(request: Any, timeout: float) -> Any:
        nonlocal sent
        if sent >= cap:
            raise BudgetExceededError(f"the cap of {cap} Climate Engine requests is reached; cached responses are kept")
        sent += 1
        try:
            with pilot._open_request(request, timeout) as response:
                body = response.read()
            if sent >= cap:
                json.loads(body.decode("utf-8"))  # the pilot retries an unreadable body too
        except (OSError, http.client.HTTPException, UnicodeDecodeError, json.JSONDecodeError) as error:
            _raise_attempt_failure(error, sent, cap)
        return io.BytesIO(body)

    return counted, lambda: sent


def _points_of(request: PlannedRequest, response: dict[str, Any]) -> dict[Point, pd.Series]:
    points = pilot.parse_climate_engine_points(response, request.variable)
    if set(points) != set(request.points):
        raise RuntimeError(f"{request.variable}: the API did not return exactly the requested points")
    return {point: points[point] for point in request.points}


def _install_first(path: Path, write: Callable[[Path], None]) -> None:
    """Write ``path`` through a temporary file and keep whichever run stored it first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, suffix=".partial")
    os.close(handle)
    partial = Path(name)
    try:
        write(partial)
        with contextlib.suppress(FileExistsError):  # a concurrent run stored it first; keep that value
            os.link(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def fetch_requests(plan: Sequence[PlannedRequest], cap: int) -> int:
    """Send what the cache lacks, at most ``cap`` HTTP attempts, and return the attempts made."""
    pending = check_budget(plan, cap)
    if not pending:
        return 0
    key = os.environ.get("CE_API_KEY", "").strip()
    if not key:
        raise SystemExit(f"CE_API_KEY is not set and {len(pending)} Climate Engine requests are not cached")
    open_request, sent = _attempt_cap(cap)
    for number, request in enumerate(pending, start=1):
        response = pilot.climate_engine_request(pilot.CE_ENDPOINT, request.body, key, open_request=open_request)
        # compared as escaped JSON: a quote or backslash in the key is escaped in the dump too
        if json.dumps(key)[1:-1] in json.dumps(response):
            raise RuntimeError("the response echoes the API key; nothing is cached")
        points = _points_of(request, response)  # an unusable response must not become a cache hit
        document = {
            "endpoint": pilot.CE_ENDPOINT,
            "body": request.body,
            "fetched_utc": datetime.now(UTC).isoformat(),
            "response": response,
            "values_sha256": values_sha256(points),
        }
        _install_first(request.path, functools.partial(contract.write_json, document=document))
        print(f"cached Climate Engine request {number} of {len(pending)}", file=sys.stderr)
    return sent()


def cached_points(request: PlannedRequest) -> tuple[dict[Point, pd.Series], str]:
    """The cached series of one request, by point, and when the response was fetched."""
    document = contract.read_json(request.path)
    points = _points_of(request, document["response"])
    recorded = (document.get("endpoint"), document.get("body"), document.get("values_sha256"))
    if recorded != (pilot.CE_ENDPOINT, request.body, values_sha256(points)):
        raise RuntimeError(f"{request.path} does not match its request and recorded SHA-256; delete it to ask again")
    return points, str(document["fetched_utc"])


def values_sha256(series: Mapping[Point, pd.Series]) -> str:
    """SHA-256 over each point's dates and values: the record of what a live product answered."""
    digest = hashlib.sha256()
    for (longitude, latitude), values in series.items():
        digest.update(f"{longitude},{latitude}:{len(values)}:".encode())
        digest.update(np.ascontiguousarray(values.index.values.astype("datetime64[s]").astype("<i8")).tobytes())
        digest.update(np.ascontiguousarray(values.to_numpy(dtype="<f8")).tobytes())
    return digest.hexdigest()


@functools.cache
def _earth_engine() -> tuple[Any, dict[str, Any]]:
    """Initialize Earth Engine and return it with the grid both collections share."""
    ee = pilot.initialize_ee(pilot.require_ee_project())
    daily = pilot.native_grid(ee.ImageCollection(pilot.DAILY_COLLECTION).limit(1))
    if not pilot.grids_match(daily, pilot.native_grid(ee.ImageCollection(pilot.DROUGHT_COLLECTION).limit(1))):
        raise RuntimeError("the daily and precomputed collections do not share a grid, so comparing would resample")
    return ee, daily


def _field_cache_hash(dataset: xr.Dataset, request_sha256: str, meta: Mapping[str, Any]) -> str:
    # Keep the pilot's value digest comparable to the published report.
    return request_hash(
        {
            "request_sha256": request_sha256,
            "metadata": meta,
            "grid": {dim: dataset[dim].values.tolist() for dim in ("x", "y")},
            "band_dims": {name: list(band.dims) for name, band in dataset.data_vars.items()},
        }
    )


def _cached_field(
    collection: str,
    document: Mapping[str, Any],
    read: Callable[[Any, dict[str, Any]], tuple[xr.Dataset, dict[str, Any]]],
) -> tuple[xr.Dataset, dict[str, Any]]:
    """A gridded read, from the cache or from Earth Engine, with its revision and value checksum."""
    request_sha256 = request_hash({"collection": collection, **document})
    name = f"{collection.replace('/', '_')}-{request_sha256}.nc"
    path = CACHE_DIR / "earthengine" / name
    if not path.exists():
        ee, native = _earth_engine()
        # the revision is read before the values, as the pilot does
        revision = pilot.collection_revision(ee, collection)
        dataset, extra = read(ee, pilot.crop_grid_to_bbox(native, tuple(document["bbox"])))
        dataset = dataset.load()
        meta = {"revision": revision, "values_sha256": pilot.input_checksum(dataset), **extra}
        dataset.attrs = {
            "provider_meta": json.dumps(meta),
            "cache_sha256": _field_cache_hash(dataset, request_sha256, meta),
        }
        for variable in dataset.variables.values():
            variable.encoding = {}
        _install_first(path, lambda target: dataset.to_netcdf(target, engine="h5netcdf"))
    dataset = xr.load_dataset(path, engine="h5netcdf")
    meta = json.loads(dataset.attrs["provider_meta"])
    if pilot.input_checksum(dataset) != meta["values_sha256"] or dataset.attrs.get("cache_sha256") != _field_cache_hash(
        dataset, request_sha256, meta
    ):
        raise RuntimeError(f"{path} does not match its recorded SHA-256; move it out of the cache before reading again")
    return dataset, meta


def read_gridmet_inputs(bbox: Sequence[float]) -> tuple[xr.Dataset, dict[str, Any]]:
    """Monthly gridMET ``pr``, ``eto`` and ``etr`` totals over ``bbox``, as the pilot reads them."""
    document = {"bbox": [float(v) for v in bbox], "years": list(pilot.INPUT_YEARS), "sum": "calendar_month"}
    return _cached_field(
        pilot.DAILY_COLLECTION,
        document,
        lambda ee, grid: (pilot.open_monthly_gridmet(ee, tuple(document["bbox"]), grid), {}),
    )


def read_drought_reference(bbox: Sequence[float], pentad_shift_days: int = 0) -> tuple[xr.Dataset, dict[str, Any]]:
    """One ``GRIDMET/DROUGHT`` pentad per month over ``bbox``, chosen by the pilot's rule after the shift."""
    document = {
        "bbox": [float(v) for v in bbox],
        "years": list(pilot.COMPARISON_YEARS),
        "pentad_shift_days": pentad_shift_days,
    }

    def read(ee: Any, grid: dict[str, Any]) -> tuple[xr.Dataset, dict[str, Any]]:
        dataset, anchor = pilot.open_drought_reference(
            ee, pilot.month_ends(*pilot.COMPARISON_YEARS), grid, shift_days=pentad_shift_days
        )
        return dataset, {"anchor": anchor}

    return _cached_field(pilot.DROUGHT_COLLECTION, document, read)


def parse_points(value: Any) -> list[Point]:
    """``[[longitude, latitude], ...]`` in degrees, without duplicates."""
    if not isinstance(value, list) or any(
        not isinstance(point, list) or len(point) != 2 or any(type(v) not in (int, float) for v in point)
        for point in value
    ):
        raise contract.ContractError(f"points: expected [[longitude, latitude], ...], not {value!r}")
    if not all(-180 <= longitude <= 180 and -90 <= latitude <= 90 for longitude, latitude in value):
        raise contract.ContractError(f"points: {value!r} is not longitude, latitude in degrees")
    points = [(float(longitude), float(latitude)) for longitude, latitude in value]
    if not points or len(set(points)) != len(points):
        raise contract.ContractError("points: expected at least one point and no duplicates")
    return points
