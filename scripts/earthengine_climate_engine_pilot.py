"""Cross-validation pilot: climate_indices against Earth Engine and Climate Engine.

Compares SPI, SPEI and EDDI computed by this library with two references, kept
separate in the report:

* A. the precomputed ``GRIDMET/DROUGHT`` pentad collection in the Earth Engine
  Data Catalog (non-parametric standardization, documented common baseline
  1981-2016);
* B. the Climate Engine API ``/timeseries/standard_index/coordinates`` endpoint
  (``distribution=nonparametric``, ``start_year=1981``, ``end_year=2016``).

Both references standardize by rank with a plotting position, so this script
uses ``Distribution.empirical`` (SEI plotting position ``(k + 1) / (n + 2)``)
for SPI and SPEI and :func:`climate_indices.eddi` (Tukey plotting position) rather than
gamma or log-logistic. The method alignment table and every known mismatch are
recorded in ``docs/research/earthengine-climate-engine-pilot.md``; nothing here
tunes a setting to a reference output.

Region: the Apalachicola-Chattahoochee-Flint basin bounding box, read on the
native 4-km gridMET grid. Monthly accumulation is performed server-side in
Earth Engine (one image per calendar month) because the daily collection holds
about 17,000 images; see the Xee guidance on consolidating work server-side.

Credentials (never logged, never committed):

* ``EE_PROJECT`` -- a Google Cloud project registered for Earth Engine.
  Authentication itself is OAuth2: run ``earthengine authenticate`` once, or set
  ``EE_SERVICE_ACCOUNT`` and ``EE_PRIVATE_KEY_FILE``. A Google Cloud *API key*
  cannot authenticate the Earth Engine API.
* ``CE_API_KEY`` -- a Climate Engine API key. When it is absent, reference B is
  reported as pending and only reference A runs.

Run: ``uv run --extra earthengine scripts/earthengine_climate_engine_pilot.py``

Add ``--check-metrics-library`` to recompute reference A through the protocol measures in
``intercomparison/metrics.py`` (REFIMPL-16) and compare them with this script's own figures and the
committed ``pilot-metrics.json``; it writes nothing.
"""

from __future__ import annotations

import argparse
import calendar
import functools
import gzip
import hashlib
import http.client
import importlib.util
import json
import logging
import math
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.message import Message
from email.utils import parsedate_to_datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import ndtri

from climate_indices import compute, eddi, standardized_index
from climate_indices.drought.indices import Distribution
from climate_indices.logging_config import configure_logging
from climate_indices.provenance import software_identity

# Region and period. The bounding box is a rectangle around HUC 0313, not the
# basin polygon: the comparison is per grid cell, so a polygon clip would only
# change which cells are counted, and the rectangle keeps both references on one
# grid.
PILOT_BBOX = (-85.7, 29.5, -83.3, 35.0)
DAILY_COLLECTION = "IDAHO_EPSCOR/GRIDMET"
DROUGHT_COLLECTION = "GRIDMET/DROUGHT"
TIME_START_PROPERTY = "system:time_start"
MONTHLY_SUM_CELL_METHODS = "time: sum"
HIGH_VOLUME_URL = "https://earthengine-highvolume.googleapis.com"
# Earth Engine's requests.Session pools 10 connections per host; more xee threads than that
# discard connections and warn.
XEE_EXECUTOR = {"max_workers": 10}
CE_ENDPOINT = "https://api.climateengine.org/timeseries/standard_index/coordinates"
CE_NATIVE_ENDPOINT = "https://api.climateengine.org/timeseries/native/coordinates"
CE_POINTS = ((-84.9, 30.7), (-84.4, 33.0), (-84.0, 34.5))

# The catalog's documented common baseline for the precomputed drought indices.
CALIBRATION_YEARS = (1981, 2016)
# Input window: 1981 minus the longest scale, so a 12-month value exists at 1981-01.
INPUT_YEARS = (1980, 2024)
# Comparison window: the whole record the calibration and the catalog cover.
COMPARISON_YEARS = (1981, 2024)

# climate_indices calendar-month scales mapped to the catalog's nearest fixed-day
# scale. The window definitions differ (calendar month versus trailing days); the
# report quantifies and states that difference rather than hiding it.
SCALES = {1: "30d", 3: "90d", 6: "180d", 12: "1y"}
SCALE_DAYS = {1: 30, 3: 90, 6: 180, 12: 365}

# The catalog's documented SPI/SPEI/EDDI interpretation bins, ordered from
# exceptional drought to exceptional wet, as inclusive lower edges.
USDM_EDGES = np.array([-np.inf, -2.0, -1.6, -1.3, -0.8, -0.5, 0.5, 0.8, 1.3, 1.6, 2.0, np.inf])

# Plausible domain-mean monthly totals for the pilot region, in millimetres. The
# bounds are wide and region-specific on purpose: they exist to catch a unit
# mistake, not to judge the climate.
MONTHLY_TOTAL_BANDS = {"precipitation": (5.0, 500.0), "reference_et": (1.0, 500.0), "alfalfa_et": (1.0, 600.0)}

# North-up degree grids only; the bounding box is EPSG:4326 and a metric grid would
# need ``fit_geometry`` instead of a crop.
DEGREE_GRID_LIMIT = 1.0

# Both references are read over one connection budget; the timeout is recorded with
# a pending result so a failed read is reproducible from the metrics.
HTTP_TIMEOUT_SECONDS = 180
# One read of a four-decade daily series takes 80-110 seconds, and the first paired
# attempt lost the whole reference B block to a single 180-second read timeout (#1571).
# A transient stall is retried with a growing wait before it is reported.
CE_ATTEMPTS = 3
CE_RETRY_DELAY_SECONDS = 15

SYSTEM_INDEX = "system:index"
SYSTEM_VERSION = "system:version"
METRICS_FILENAME = "pilot-metrics.json"
# The protocol measures of REFIMPL-16, which --check-metrics-library runs the pilot through.
METRICS_LIBRARY = Path(__file__).resolve().parents[1] / "intercomparison" / "metrics.py"
MANIFEST_FILENAME = "tukey-image-manifest.json.gz"
FOLLOWUP_KEY = "tukey_followup_1571"
CONTROL_TOLERANCE_A = "all original reference A metrics match to absolute tolerance 1e-10"
CONTROL_TOLERANCE = "all original metrics match to absolute tolerance 1e-10"


class ClimateEngineTransportError(RuntimeError):
    """A Climate Engine response was refused or unreadable, with a sanitized message."""


class _RefuseRedirect(urllib.request.HTTPRedirectHandler):
    """Never forward a credential to a redirect target.

    ``urllib`` copies ``Authorization`` to the new host, including an https-to-http
    downgrade, so a redirect is reported as an HTTP error instead of followed.
    """

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> urllib.request.Request | None:
        return None


_OPENER = urllib.request.build_opener(_RefuseRedirect())


def _open_request(request: urllib.request.Request, timeout: float) -> Any:
    """Open a request without following redirects."""
    return _OPENER.open(request, timeout=timeout)


@dataclass(frozen=True)
class MonthEnd:
    """One calendar month and the last day that identifies it."""

    year: int
    month: int
    last_day: np.datetime64

    @property
    def label(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"


def month_ends(start_year: int, end_year: int) -> list[MonthEnd]:
    """Return every calendar month end from January ``start_year`` to December ``end_year``."""
    return [
        MonthEnd(
            year,
            month,
            np.datetime64(f"{year:04d}-{month:02d}-{calendar.monthrange(year, month)[1]:02d}"),
        )
        for year in range(start_year, end_year + 1)
        for month in range(1, 13)
    ]


def last_pentad_index_per_month(stamps_ms: Any, months: list[MonthEnd], shift_days: int = 0) -> list[int]:
    """Index the pentad image that ends each calendar month.

    Each month takes the latest pentad whose timestamp is on or before that
    month's last day, so a month never borrows a pentad from the next one.
    Returns ``-1`` for a month with no pentad at all, which the caller reports
    rather than interpolating. ``shift_days`` reads each timestamp as standing
    for that many days later, for a catalog that stamps the start of a window.
    """
    stamps = pd.DatetimeIndex(pd.to_datetime(np.asarray(stamps_ms, dtype="int64"), unit="ms")).normalize()
    stamps += pd.Timedelta(days=shift_days)
    chosen: list[int] = []
    for month in months:
        candidates = np.nonzero(stamps <= month.last_day)[0]
        chosen.append(int(candidates[-1]) if candidates.size else -1)
    return chosen


def usdm_bin(values: np.ndarray) -> np.ndarray:
    """Bin a standardized index into the catalog's documented category integers."""
    binned = np.digitize(np.asarray(values, dtype="float64"), USDM_EDGES[1:-1], right=False)
    return np.asarray(binned, dtype=np.int8)


def comparison_metrics(ours: Any, theirs: Any) -> dict[str, float]:
    """Summarize agreement over the pairs where both values exist.

    ``bias`` is ``mean(ours - theirs)``; ``category_agreement`` is the fraction of
    pairs in the same documented category, and ``category_within_one`` allows one
    class of disagreement. Missing pairs are dropped before binning, so a NaN
    never counts as agreement.
    """
    a = np.asarray(ours, dtype="float64").ravel()
    b = np.asarray(theirs, dtype="float64").ravel()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} versus {b.shape}")
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    if a.size == 0:
        return {"n": 0.0}
    difference = a - b
    spread = float(np.std(b, ddof=1)) if b.size > 1 else float("nan")
    correlated = a.size > 1 and np.ptp(a) > 0 and np.ptp(b) > 0
    return {
        "n": float(a.size),
        # Reported separately so the report can show that part of the bias is a
        # property of the plotting-position convention rather than of the data.
        "mean_ours": float(np.mean(a)),
        "mean_theirs": float(np.mean(b)),
        "bias": float(np.mean(difference)),
        "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "correlation": float(np.corrcoef(a, b)[0, 1]) if correlated else float("nan"),
        "max_abs_difference": float(np.max(np.abs(difference))),
        # scale-free error, comparable between indices and scales
        "normalized_rmse": float(np.sqrt(np.mean(difference**2)) / spread) if spread else float("nan"),
        "category_agreement": float(np.mean(usdm_bin(a) == usdm_bin(b))),
        "category_within_one": float(np.mean(np.abs(usdm_bin(a).astype(int) - usdm_bin(b).astype(int)) <= 1)),
    }


def require_ee_project() -> str:
    """Return ``EE_PROJECT`` or exit with the setup the user has to do."""
    project = os.environ.get("EE_PROJECT", "").strip()
    if not project:
        raise SystemExit(
            "EE_PROJECT is not set. Set it to a Google Cloud project registered for Earth Engine, e.g.\n"
            "  export EE_PROJECT=your-project-id\n"
            "and authenticate once with `uv run --extra earthengine earthengine authenticate`."
        )
    return project


def quiet_library_logs() -> None:
    """Drop the library's per-call INFO events, which bury the pilot's own figures.

    Setting ``CLIMATE_INDICES_LOG_LEVEL`` keeps the level it names.
    """
    if "CLIMATE_INDICES_LOG_LEVEL" in os.environ:
        configure_logging()
    else:
        logging.getLogger("climate_indices").setLevel(logging.WARNING)


def initialize_ee(project: str) -> Any:
    """Initialize Earth Engine without ever printing or logging a credential."""
    import ee

    service_account = os.environ.get("EE_SERVICE_ACCOUNT", "").strip()
    key_file = os.environ.get("EE_PRIVATE_KEY_FILE", "").strip()
    if service_account and key_file:
        credentials = ee.ServiceAccountCredentials(service_account, key_file)
        ee.Initialize(credentials=credentials, project=project, url=HIGH_VOLUME_URL)
    else:
        ee.Initialize(project=project, url=HIGH_VOLUME_URL)
    return ee


def monthly_server_side(ee: Any, collection: Any, months: list[MonthEnd]) -> Any:
    """Sum a daily collection over each calendar month, server-side.

    One image per month is what makes the daily collection affordable to read:
    about 550 images instead of about 17,000. Each image's timestamp is the
    month's last day, so the time coordinate matches the comparison window.
    """
    images = []
    for month in months:
        start = ee.Date.fromYMD(month.year, month.month, 1)
        last_day = start.advance(1, "month").advance(-1, "day")
        images.append(
            collection.filterDate(start, last_day.advance(1, "day")).sum().set(TIME_START_PROPERTY, last_day.millis())
        )
    return ee.ImageCollection(images)


def native_grid(collection: Any) -> dict[str, Any]:
    """Native grid of a collection, before any cropping."""
    from xee import helpers

    return dict(helpers.extract_grid_params(collection))


def crop_grid_to_bbox(native: dict[str, Any], bbox: tuple[float, float, float, float]) -> dict[str, Any]:
    """Crop a north-up degree grid to the smallest pixel-aligned window covering ``bbox``.

    The crop keeps the source pixel edges, so Earth Engine returns stored pixel
    values instead of resampling them onto a different origin. Snapping to the
    native lattice is what makes the two references comparable cell by cell.
    """
    scale_x, shear_x, origin_x, shear_y, scale_y, origin_y = native["crs_transform"]
    if shear_x or shear_y:
        raise ValueError("only north-up grids without shear are supported")
    if not (0 < abs(scale_x) < DEGREE_GRID_LIMIT and 0 < abs(scale_y) < DEGREE_GRID_LIMIT):
        raise ValueError("grid pixel size is not in degrees, but the bounding box is in EPSG:4326")
    lon_min, lat_min, lon_max, lat_max = bbox
    column_first = math.floor((lon_min - origin_x) / scale_x)
    column_last = math.ceil((lon_max - origin_x) / scale_x)
    row_first = math.floor((origin_y - lat_max) / abs(scale_y))
    row_last = math.ceil((origin_y - lat_min) / abs(scale_y))
    cropped = dict(native)
    cropped["crs_transform"] = (
        scale_x,
        0.0,
        origin_x + column_first * scale_x,
        0.0,
        scale_y,
        origin_y - row_first * abs(scale_y),
    )
    cropped["shape_2d"] = (column_last - column_first, row_last - row_first)
    return cropped


def grids_match(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Whether two grid parameter sets describe the same pixels in the same projection."""
    return (
        left.get("crs") == right.get("crs")
        and left["shape_2d"] == right["shape_2d"]
        and bool(
            np.allclose(
                np.asarray(left["crs_transform"], dtype="float64"),
                np.asarray(right["crs_transform"], dtype="float64"),
                rtol=0.0,
                atol=1e-9,
            )
        )
    )


def check_monthly_totals(values: Any, name: str, *, check_pilot_mean: bool = True) -> None:
    """Validate monthly totals and, for the pilot region, check the mean for unit errors."""
    finite = np.asarray(values, dtype="float64")
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise RuntimeError(f"{name} holds no finite values")
    if finite.min() < 0.0:
        raise RuntimeError(f"{name} holds negative values, which no monthly total of this band can be")
    if not check_pilot_mean:
        return
    low, high = MONTHLY_TOTAL_BANDS[name]
    domain_mean = float(np.mean(finite))
    if not low <= domain_mean <= high:
        raise RuntimeError(
            f"{name} has a domain mean of {domain_mean:.3g} mm per month, outside the plausible "
            f"{low:g}-{high:g} mm band for this region; check the source unit before trusting the result"
        )


def image_manifest(ee: Any, collection: Any) -> list[dict[str, Any]]:
    """Record image identifiers and exposed versions without reading pixel values."""
    rows = (
        collection.toList(collection.size())
        .map(
            lambda image: ee.Dictionary(
                {
                    "id": ee.Image(image).id(),
                    SYSTEM_INDEX: ee.Image(image).get(SYSTEM_INDEX),
                    SYSTEM_VERSION: ee.Image(image).get(SYSTEM_VERSION),
                }
            )
        )
        .getInfo()
    )
    return [{name: row.get(name) for name in ("id", SYSTEM_INDEX, SYSTEM_VERSION)} for row in rows]


def open_monthly_gridmet(
    ee: Any,
    bbox: tuple[float, float, float, float],
    grid: dict[str, Any],
    manifest: dict[str, Any] | None = None,
) -> xr.Dataset:
    """Open daily gridMET ``pr`` and ``eto`` as calendar-month sums on the cropped native grid.

    Units: gridMET publishes ``pr`` and ``eto`` as millimetres per day, so a
    monthly sum is millimetres per month, which is what the index functions take.
    Temperature is not read, so the kelvin bands never enter the comparison.
    """
    months = month_ends(*INPUT_YEARS)
    collection = (
        ee.ImageCollection(DAILY_COLLECTION)
        .filterDate(f"{INPUT_YEARS[0]}-01-01", f"{INPUT_YEARS[1] + 1}-01-01")
        .filterBounds(ee.Geometry.Rectangle(bbox))
        .select(["pr", "eto", "etr"])
    )
    if manifest is not None:
        manifest[DAILY_COLLECTION] = image_manifest(ee, collection)
    dataset = xr.open_dataset(
        monthly_server_side(ee, collection, months), engine="ee", executor_kwargs=XEE_EXECUTOR, **grid
    ).load()
    if dataset.sizes.get("time") != len(months):
        raise RuntimeError(f"expected {len(months)} monthly steps, got {dataset.sizes.get('time')}")
    dataset = dataset.assign_coords(time=("time", [month.last_day for month in months]))
    dataset = dataset.rename({"pr": "precipitation", "eto": "reference_et", "etr": "alfalfa_et"})
    for name in ("precipitation", "reference_et", "alfalfa_et"):
        check_monthly_totals(dataset[name].values, name, check_pilot_mean=bbox == PILOT_BBOX)
    dataset["precipitation"].attrs.update(
        units="mm",
        long_name="precipitation total",
        standard_name="precipitation_amount",
        cell_methods=MONTHLY_SUM_CELL_METHODS,
        comment="calendar-month sum of daily gridMET pr",
    )
    dataset["reference_et"].attrs.update(
        units="mm",
        long_name="ASCE grass reference evapotranspiration total",
        standard_name="water_potential_evapotranspiration_amount",
        cell_methods=MONTHLY_SUM_CELL_METHODS,
        comment="calendar-month sum of daily gridMET eto",
    )
    dataset["alfalfa_et"].attrs.update(
        units="mm",
        long_name="ASCE alfalfa reference evapotranspiration total",
        standard_name="water_potential_evapotranspiration_amount",
        cell_methods=MONTHLY_SUM_CELL_METHODS,
        comment="calendar-month sum of daily gridMET etr; the catalog does not say which reference crop its EDDI uses",
    )
    return dataset


def open_drought_reference(
    ee: Any,
    comparison_months: list[MonthEnd],
    grid: dict[str, Any],
    manifest: dict[str, Any] | None = None,
    shift_days: int = 0,
) -> tuple[xr.Dataset, dict[str, float]]:
    """Open one pentad per month from ``GRIDMET/DROUGHT`` on the shared grid.

    Only one pentad per month enters the comparison, so the chosen images are
    listed client-side from a single timestamp query instead of reading every
    pentad. ``comparison_months`` covers the comparison window, which starts after
    the input window's first year. Returns the dataset and a summary of how far
    each chosen pentad sits from its month end, which the report reports as the
    sampling offset rather than hiding it.
    """
    collection = (
        ee.ImageCollection(DROUGHT_COLLECTION)
        .filterDate(f"{COMPARISON_YEARS[0]}-01-01", f"{COMPARISON_YEARS[1] + 1}-01-01")
        .sort(TIME_START_PROPERTY)
    )
    stamps = collection.aggregate_array(TIME_START_PROPERTY).getInfo()
    chosen = last_pentad_index_per_month(stamps, comparison_months, shift_days)
    missing = [comparison_months[position].label for position, index in enumerate(chosen) if index < 0]
    if missing:
        raise RuntimeError(f"no pentad found for {len(missing)} months, first {missing[0]}")
    if len(set(chosen)) != len(chosen):
        raise RuntimeError("two months selected the same pentad; the sampling rule is ambiguous")
    images = collection.toList(collection.size())
    selected = ee.ImageCollection(ee.List(chosen).map(lambda index: images.get(index)))
    if manifest is not None:
        manifest[DROUGHT_COLLECTION] = image_manifest(ee, selected)
    dataset = xr.open_dataset(selected, engine="ee", executor_kwargs=XEE_EXECUTOR, **grid)
    if dataset.sizes.get("time") != len(comparison_months):
        raise RuntimeError(f"expected {len(comparison_months)} pentads, got {dataset.sizes.get('time')}")

    # Read only the twelve bands the comparison uses; the collection carries 26.
    wanted_bands = sorted({f"{index}{suffix}" for suffix in SCALES.values() for index in ("spi", "spei", "eddi")})
    absent = [band for band in wanted_bands if band not in dataset]
    if absent:
        raise RuntimeError(f"{DROUGHT_COLLECTION} does not carry {absent}; check the catalog band names")
    dataset = dataset[wanted_bands]

    # Whole-day offsets from integer milliseconds, so a pentad stamped at 06:00 UTC
    # still counts as the calendar day it lands on.
    milliseconds_per_day = 86_400_000
    anchor_days: list[int] = []
    for position, index in enumerate(chosen):
        month_end_day = int(
            np.datetime64(comparison_months[position].last_day).astype("datetime64[ms]").astype("int64")
        )
        stamp_day = int(stamps[int(index)]) // milliseconds_per_day + shift_days  # the day the selection read
        anchor_days.append(int(month_end_day // milliseconds_per_day - stamp_day))
    anchor = {
        "pentads_read": float(len(chosen)),
        "anchor_days_before_month_end_min": float(min(anchor_days)),
        "anchor_days_before_month_end_mean": float(float(np.mean(anchor_days))),
        "anchor_days_before_month_end_max": float(max(anchor_days)),
    }
    return dataset.assign_coords(time=("time", [month.last_day for month in comparison_months])), anchor


def tukey_probabilities(calibration: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Use EDDI's strict rank count, exact thirds, and bounded endpoint ranks.

    The EDDI kernel cannot be used unchanged: it uses rounded constants, accepts
    two calibration values, and lets values above the maximum exceed probability 1.
    This pilot keeps SEI's ten-value threshold and exact inverse normal instead.
    """
    below = np.zeros(values.shape, dtype="float64")
    for year in calibration:
        below += year < values
    count = np.count_nonzero(~np.isnan(calibration), axis=0)
    probability = (np.minimum(below, np.maximum(count - 1, 0)) + 2 / 3) / (count + 1 / 3)
    return np.where(np.isnan(values) | (count < compute.MIN_CALIBRATION_VALUES_FOR_EMPIRICAL), np.nan, probability)


def tukey_index(data: xr.DataArray, scale: int, *, clip_negatives: bool) -> xr.DataArray:
    """Standardize the pilot's complete monthly record, without changing library code."""
    ordered = data.transpose("time", ...)
    # pandas 2 compares DatetimeIndex units in equals; Earth Engine can return second resolution.
    dates = pd.DatetimeIndex(ordered.time.values).as_unit("ns")
    years = np.asarray(dates.year, dtype=int)
    start_year, end_year = int(years[0]), int(years[-1])
    expected_dates = pd.date_range(f"{start_year}-01-31", f"{end_year}-12-31", freq=pd.offsets.MonthEnd()).as_unit("ns")
    if not dates.equals(expected_dates):
        raise ValueError("Tukey pilot requires complete January-to-December monthly input")
    initial, final = CALIBRATION_YEARS
    if start_year > initial or end_year < final:
        raise ValueError("Tukey pilot input does not cover the Calibration Period")
    values = np.asarray(ordered.values, dtype="float64")
    scaled = compute.prepare_scaled(
        values, scale, compute.Periodicity.monthly, clip_negatives=clip_negatives, spatial_time_major=values.ndim > 2
    )
    # All-missing inputs return unfolded from prepare_scaled.
    scaled = scaled.reshape((len(dates) // 12, 12) + values.shape[1:])
    calibration = scaled[initial - start_year : final - start_year + 1]
    normal = ndtri(tukey_probabilities(calibration, scaled)).reshape(values.shape)
    return (
        ordered.copy(data=normal)
        .transpose(*data.dims)
        .assign_attrs(plotting_position="Tukey exact thirds, strict-below rank, bounded endpoints", units="1")
    )


def compute_indices(dataset: xr.Dataset, spi_spei_position: str = "sei") -> dict[str, xr.DataArray]:
    """Compute SPI, SPEI and EDDI at every scale with the reference-matching distribution.

    SPEI's input is a signed water balance, so ``clip_negatives`` is off: clipping
    would standardize a different series than either reference does.

    EDDI runs twice. The catalog does not say whether its EDDI uses grass reference
    ET (``eto``) or alfalfa reference ET (``etr``), and Climate Engine documents only
    ASCE grass reference ET. The grass variant is therefore the primary comparison,
    and the alfalfa variant is a sensitivity that tests the ambiguity instead of
    guessing at it.
    """
    precipitation = dataset["precipitation"]
    reference_et = dataset["reference_et"]
    initial, final = CALIBRATION_YEARS
    if spi_spei_position not in ("sei", "tukey"):
        raise ValueError(f"unknown SPI/SPEI plotting position: {spi_spei_position}")
    results: dict[str, xr.DataArray] = {}
    for scale in SCALES:
        for index, data in (("spi", precipitation), ("spei", precipitation - reference_et)):
            if spi_spei_position == "tukey":
                results[f"{index}_{scale}"] = tukey_index(data, scale, clip_negatives=index == "spi")
            else:
                results[f"{index}_{scale}"] = standardized_index(
                    data,
                    scale,
                    Distribution.empirical,
                    calibration_year_initial=initial,
                    calibration_year_final=final,
                    clip_negatives=index == "spi",
                )
        for name, evaporative_demand in (("eddi", reference_et), ("eddi_alfalfa", dataset["alfalfa_et"])):
            results[f"{name}_{scale}"] = eddi(
                evaporative_demand,
                scale,
                calibration_year_initial=initial,
                calibration_year_final=final,
            )
    return results


def band_for(key: str) -> str:
    """Map a result key such as ``eddi_alfalfa_3`` to its catalog band ``eddi90d``."""
    index, _, scale = key.rpartition("_")
    index = index.split("_")[0]
    return f"{index}{SCALES[int(scale)]}"


def aligned_pairs(
    ours: dict[str, xr.DataArray], reference: xr.Dataset
) -> Iterator[tuple[str, str, xr.DataArray, xr.DataArray]]:
    """Yield each index and scale with its catalog band, both aligned over the comparison window."""
    window = slice(f"{COMPARISON_YEARS[0]}-01-01", f"{COMPARISON_YEARS[1]}-12-31")
    for key, ours_da in ours.items():
        band = band_for(key)
        if band not in reference:
            continue
        ours_window, reference_window = xr.align(
            ours_da.sel(time=window), reference[band].sel(time=window), join="inner"
        )
        yield key, band, ours_window, reference_window


def compare(
    ours: dict[str, xr.DataArray], reference: xr.Dataset
) -> tuple[dict[str, dict[str, float]], dict[str, xr.DataArray]]:
    """Compare every index and scale pair over the comparison window."""
    metrics: dict[str, dict[str, float]] = {}
    fields: dict[str, xr.DataArray] = {}
    for key, band, ours_window, reference_window in aligned_pairs(ours, reference):
        metrics[key] = comparison_metrics(ours_window.values, reference_window.values)
        fields[key] = (ours_window - reference_window).assign_attrs(
            long_name=f"{key} difference (climate_indices minus {band})",
            units="standard deviations",
        )
    return metrics, fields


@functools.cache
def metrics_library() -> Any:
    """Load ``intercomparison/metrics.py``, which is a harness file and not an installed module."""
    spec = importlib.util.spec_from_file_location("intercomparison_metrics", METRICS_LIBRARY)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {METRICS_LIBRARY}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def library_metrics(ours: Any, theirs: Any) -> dict[str, float]:
    """The figures of :func:`comparison_metrics`, recomputed through the protocol measures.

    The pilot pools every cell-month into one pair, widens both arrays to float64 and bins with
    inclusive lower edges, so the library runs on the same flattened float64 pair with the
    eleven-class scale and ``lower_inclusive`` (protocol, Conventions and Category scales).
    """
    library = metrics_library()
    a = np.asarray(ours, dtype="float64").ravel()
    b = np.asarray(theirs, dtype="float64").ravel()
    agreement = library.pair_agreement(a, b)
    categories = library.category_agreement(a, b, scale="eleven", rule="lower_inclusive")
    return {
        "n": float(agreement["n"]),
        "bias": agreement["bias"],
        "mae": agreement["mae"],
        "rmse": agreement["rmse"],
        "correlation": agreement["r"],
        "max_abs_difference": agreement["max_abs"],
        "category_agreement": categories["same_class"],
        "category_within_one": categories["within_one"],
    }


def _same_figure(got: float, expected: float) -> bool:
    """Equal to rounding error, or both undefined."""
    return math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-12) or (math.isnan(got) and math.isnan(expected))


def check_metrics_library(ours: dict[str, xr.DataArray], reference: xr.Dataset, published: dict[str, Any]) -> int:
    """Recompute reference A through the metrics library and write nothing (REFIMPL-16).

    A figure fails when the library and :func:`comparison_metrics` disagree on the same arrays. A
    difference from the committed ``published`` figure is printed but is not a failure: a new
    collection revision or a newer ``climate_indices`` changes the inputs, not the library. A key
    with no figure in common, or a run that compares nothing, fails.
    """
    failures = compared = 0
    for key, _band, ours_window, reference_window in aligned_pairs(ours, reference):
        expected = comparison_metrics(ours_window.values, reference_window.values)
        got = library_metrics(ours_window.values, reference_window.values)
        names = [name for name in got if name in expected]  # the pilot's extra figures are not measures
        if not names or not expected.get("n"):  # "n" alone, at 0, compares no figure
            failures += 1
            print(f"{key}: no figure in common with the pilot MISMATCH")
        compared += len(names)
        for name in names:
            value = expected[name]
            agree = _same_figure(got[name], value)
            failures += not agree
            committed = published.get(key, {}).get(name)
            drift = "" if committed is None else f", committed {committed!r} ({got[name] - committed:+.3g})"
            print(f"{key} {name}: library {got[name]!r}, pilot {value!r}{'' if agree else ' MISMATCH'}{drift}")
    if not compared:
        failures += 1
    print(f"{failures} figure(s) where the library and the pilot disagree, of {compared} compared")
    return 1 if failures else 0


def _retryable(status: int) -> bool:
    """A timeout, throttling, or upstream failure may recover."""
    return (
        status in (HTTPStatus.REQUEST_TIMEOUT, HTTPStatus.TOO_MANY_REQUESTS)
        or status >= HTTPStatus.INTERNAL_SERVER_ERROR
    )


def _retry_after_seconds(value: str) -> float:
    """Read a Retry-After delay or HTTP date; ignore invalid or expired values."""
    try:
        try:
            delay = float(int(value))
        except ValueError:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
    except (TypeError, ValueError, OverflowError):
        return 0.0
    # ``time.sleep`` converts seconds to a 64-bit nanosecond count, so an
    # oversized delay raises OverflowError outside the request's handlers.
    if not math.isfinite(delay) or delay * 1_000_000_000 >= 2**63:
        return 0.0
    return max(0.0, delay)


def _http_error_retry(error: urllib.error.HTTPError, attempt: int, wait: float) -> tuple[str, float]:
    """Return the retry message and wait for an HTTP error, or raise when no retry is due."""
    # A remote error body can echo request headers, including the key.
    message = f"Climate Engine API returned HTTP {error.code}"
    if not _retryable(error.code) or attempt == CE_ATTEMPTS:
        raise ClimateEngineTransportError(message) from None
    headers: Message | dict[str, str] = error.headers or {}
    return message, max(wait, _retry_after_seconds(headers.get("Retry-After", "")))


def climate_engine_request(
    endpoint: str,
    body: dict[str, Any],
    key: str,
    *,
    open_request: Callable[[urllib.request.Request, float], Any] | None = None,
) -> dict[str, Any]:
    """POST one request to the Climate Engine API and return the decoded JSON.

    The request uses at most :data:`CE_ATTEMPTS` attempts in total after transport
    failures. Retry waits grow and honor a longer valid ``Retry-After`` delay.

    The key travels in the ``Authorization`` header and is never written to any
    output, logged, or embedded in an error message.
    """
    if not (key.isascii() and key.isprintable()):
        # http.client names the whole header value when it rejects one.
        raise ClimateEngineTransportError("CE_API_KEY holds control or non-ASCII characters")
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": key, "Content-Type": "application/json"},
        method="POST",
    )
    if open_request is None:
        open_request = _open_request
    decoded: Any = None
    for attempt in range(1, CE_ATTEMPTS + 1):
        wait = CE_RETRY_DELAY_SECONDS * 2 ** (attempt - 1)
        try:
            with open_request(request, HTTP_TIMEOUT_SECONDS) as response:
                decoded = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            message, wait = _http_error_retry(error, attempt, wait)
        except (http.client.HTTPException, OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            # A dropped connection, a TLS failure or a truncated body is a provider failure.
            # OSError covers resets, TLS, and read timeouts; the follow-up keeps the
            # completed reference A when this error reaches it.
            message = f"Climate Engine response unreadable: {type(error).__name__}"
            if attempt == CE_ATTEMPTS:
                raise ClimateEngineTransportError(message) from None
        else:
            break
        print(
            f"{message}; retrying in {wait} seconds (attempt {attempt + 1} of {CE_ATTEMPTS})",
            file=sys.stderr,
        )
        time.sleep(wait)
    if not isinstance(decoded, dict):
        raise RuntimeError(f"Climate Engine API returned a {type(decoded).__name__}, not a JSON object")
    return decoded


def standard_index_body(
    variable: str,
    accumulation_days: int,
    points: Sequence[tuple[float, float]] = CE_POINTS,
    calibration_years: tuple[int, int] = CALIBRATION_YEARS,
    comparison_years: tuple[int, int] = COMPARISON_YEARS,
) -> dict[str, Any]:
    """The ``timeseries/standard_index/coordinates`` request body for GRIDMET, non-parametric."""
    return {
        "coordinates": json.dumps([[lon, lat] for lon, lat in points]),
        "area_reducer": "mean",
        "dataset": "GRIDMET",
        "variable": variable,
        "distribution": "nonparametric",
        "accumulation": str(accumulation_days),
        "start_year": calibration_years[0],
        "end_year": calibration_years[1],
        "start_date": f"{comparison_years[0]}-01-01",
        "end_date": f"{comparison_years[1]}-12-31",
    }


def climate_engine_series(key: str, scale: int, variable: str) -> dict[str, Any]:
    """Request one standard-index series from the Climate Engine API.

    The request body mirrors the published parameter set: ``accumulation`` is in
    the dataset's own unit (days for the daily GRIDMET dataset) and the
    calibration window is the catalog baseline.
    """
    body = standard_index_body(variable, SCALE_DAYS[scale])
    return {"request": body, "response": climate_engine_request(CE_ENDPOINT, body, key)}


def climate_engine_native(key: str, dataset: str, variable: str, start_date: str, end_date: str) -> dict[str, Any]:
    """Request one raw variable series from the Climate Engine API.

    The native endpoint returns the dataset's own values, which is what an index
    computed here needs as input rather than a finished standardized index.
    """
    body = {
        "coordinates": json.dumps([[lon, lat] for lon, lat in CE_POINTS]),
        "area_reducer": "mean",
        "dataset": dataset,
        "variable": variable,
        "start_date": start_date,
        "end_date": end_date,
    }
    return {"request": body, "response": climate_engine_request(CE_NATIVE_ENDPOINT, body, key)}


def _value_column(columns: dict[str, Any], variable: str) -> str:
    """Name the record column that holds ``variable``.

    The standard-index endpoint names the column after the variable; the native
    endpoint appends the catalog unit, as in "pr (mm)".
    """
    if variable in columns:
        return variable
    found = next((name for name in columns if name.split(" ")[0] == variable and name != "Date"), "")
    if not found:
        raise RuntimeError(f"records carry {sorted(columns)}, none of them {variable!r}")
    return found


def parse_climate_engine_points(payload: dict[str, Any], variable: str) -> dict[tuple[float, float], pd.Series]:
    """Turn a Climate Engine time-series response into one dated Series per point.

    The response holds a list of blocks under ``Data``, one per requested
    coordinate and labelled by ``Metadata.DRI_OBJECTID``. Each block's ``Data`` is
    a list of ``{"Date": ..., "<variable>": value}`` records at the dataset's own
    cadence, so a daily dataset returns a daily index series. The API marks a
    missing observation with ``-9999``, which becomes NaN here so it cannot enter
    a comparison as a real value.
    """
    points: dict[tuple[float, float], pd.Series] = {}
    for block in payload["Data"]:
        label = block["Metadata"]["DRI_OBJECTID"]
        try:
            coordinates = json.loads(label)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"could not read the point label {label!r} from the response") from error
        if len(coordinates) != 2:  # noqa: PLR2004 - a point is a longitude and a latitude
            raise RuntimeError(f"expected a point coordinate, got {label!r}")
        records = block["Data"]
        if not records:
            raise RuntimeError(f"no records for point {label!r}")
        value_column = _value_column(records[0], variable)
        index = pd.to_datetime([record["Date"] for record in records], format="%Y-%m-%d", errors="coerce")
        if index.hasnans or not index.is_unique:
            raise RuntimeError("the response dates must be valid and unique for each point")
        values = np.asarray([record[value_column] for record in records], dtype="float64")
        series = pd.Series(values, index=index, name=variable)
        point = (float(coordinates[0]), float(coordinates[1]))
        if point in points:
            raise RuntimeError(f"the response repeats point {label!r}")
        points[point] = series.where(series > -9999.0)
    return points


def sample_at_month_ends(series: pd.Series, months: list[MonthEnd]) -> np.ndarray:
    """Take each month end's value from a possibly finer series.

    Uses the last observation at most four days before the month end. Longer
    gaps stay missing instead of copying a stale observation across months.
    """
    if not series.index.is_monotonic_increasing:
        series = series.sort_index()
    values = series.reindex(
        pd.DatetimeIndex([month.last_day for month in months]), method="ffill", tolerance=pd.Timedelta(days=4)
    )
    return np.asarray(values.to_numpy(dtype="float64"))


def compare_climate_engine(
    ours: dict[str, xr.DataArray], key: str
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Compare every index and scale at the Climate Engine points.

    Returns pooled metrics per index and scale, plus the per-point metrics, the
    nearest grid cell used for each point, and the request that produced them.
    Only summaries are kept: the raw response is a daily series of about 16,000
    records per point.
    """
    window = pd.DatetimeIndex([month.last_day for month in month_ends(*COMPARISON_YEARS)])
    metrics: dict[str, dict[str, float]] = {}
    detail: dict[str, Any] = {}
    for scale in SCALES:
        for index in ("spi", "spei", "eddi"):
            key_name = f"{index}_{scale}"
            response = climate_engine_series(key, scale, index)
            points = parse_climate_engine_points(response["response"], index)
            if set(points) != set(CE_POINTS):
                raise RuntimeError(f"{key_name}: the API did not return exactly the requested points")
            pooled_ours: list[np.ndarray] = []
            pooled_theirs: list[np.ndarray] = []
            per_point: dict[str, dict[str, float]] = {}
            cells: list[list[float]] = []
            for (longitude, latitude), theirs in points.items():
                cell = ours[key_name].sel(x=longitude, y=latitude, method="nearest")
                # Select by the same month ends used to sample the API series, so
                # the two sides line up by date rather than by position.
                grid_series = np.asarray(cell.sel(time=window).values, dtype="float64")
                their_samples = sample_at_month_ends(theirs, month_ends(*COMPARISON_YEARS))
                if grid_series.shape != their_samples.shape:
                    raise RuntimeError(
                        f"{key_name}: {grid_series.shape[0]} grid steps against "
                        f"{their_samples.shape[0]} sampled API steps"
                    )
                per_point[f"{longitude},{latitude}"] = comparison_metrics(grid_series, their_samples)
                cells.append([float(cell["x"]), float(cell["y"])])
                pooled_ours.append(grid_series)
                pooled_theirs.append(their_samples)
            metrics[key_name] = comparison_metrics(np.concatenate(pooled_ours), np.concatenate(pooled_theirs))
            detail[key_name] = {
                "points": per_point,
                "grid_cells": cells,
                "request": response["request"],
            }
    return metrics, detail


def plot_differences(fields: dict[str, xr.DataArray], directory: Path) -> list[str]:
    """Write one map per index and scale showing where the largest differences sit."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    written = []
    for name, field in fields.items():
        mean_field = field.mean("time")
        magnitudes = np.abs(mean_field.values)
        finite = magnitudes[np.isfinite(magnitudes)]
        limit = (float(np.percentile(finite, 99)) if finite.size else 0.0) or 1.0
        figure, axis = plt.subplots(figsize=(6, 4.5))
        mesh = axis.pcolormesh(
            field["x"].values,
            field["y"].values,
            mean_field.values,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            shading="auto",
        )
        figure.colorbar(mesh, ax=axis, label="standard deviations")
        axis.set_title(f"{name}: mean difference (climate_indices minus reference)")
        axis.set_xlabel("longitude")
        axis.set_ylabel("latitude")
        figure.tight_layout()
        figure.savefig(directory / f"difference-{name}.png", dpi=120)
        plt.close(figure)
        written.append(f"difference-{name}.png")
    return written


def expected_rank_reduction(n: int) -> float:
    """Compute the distinct-rank expectation from formulas, not measured inputs."""
    ranks = np.arange(1, n + 1, dtype="float64")
    return float(np.mean(ndtri((ranks + 1) / (n + 2)) - ndtri((ranks - 1 / 3) / (n + 1 / 3))))


def check_baseline(current: dict[str, Any], baseline: dict[str, Any]) -> None:
    """Stop if any original metric changes beyond floating-point reduction noise."""
    if current.keys() != baseline.keys():
        raise RuntimeError("baseline drift: index keys changed")
    for index, metrics in baseline.items():
        for name, expected in metrics.items():
            if not np.isclose(current[index][name], expected, rtol=0, atol=1e-10, equal_nan=True):
                raise RuntimeError(f"baseline drift: {index} {name}: {current[index][name]} versus {expected}")


def paired_metrics(sei: xr.DataArray, tukey: xr.DataArray, reference: xr.DataArray) -> dict[str, Any]:
    """Use identical finite pairs for both positions, every period, and monthly bias."""
    sei, tukey, reference = xr.align(sei, tukey, reference, join="exact")
    reference = reference.transpose(*sei.dims)
    tukey = tukey.transpose(*sei.dims)
    valid = np.isfinite(sei) & np.isfinite(tukey) & np.isfinite(reference)
    sei, tukey, reference = (array.where(valid) for array in (sei, tukey, reference))
    result: dict[str, Any] = {}
    post_calibration = (CALIBRATION_YEARS[1] + 1, COMPARISON_YEARS[1])
    for initial, final in (COMPARISON_YEARS, CALIBRATION_YEARS, post_calibration):
        window = slice(f"{initial}-01-01", f"{final}-12-31")
        a, b = (
            comparison_metrics(array.sel(time=window).values, reference.sel(time=window).values)
            for array in (sei, tukey)
        )
        result[f"{initial}-{final}"] = {"sei": a, "tukey": b, "change": {name: b[name] - a[name] for name in a}}
    result["calendar_month_bias"] = {
        name: [
            comparison_metrics(
                array.sel(time=array.time.dt.month == month).values,
                reference.sel(time=reference.time.dt.month == month).values,
            ).get("bias")
            for month in range(1, 13)
        ]
        for name, array in (("sei", sei), ("tukey", tukey))
    }
    return result


def followup_climate_engine(
    sei: dict[str, xr.DataArray],
    tukey: dict[str, xr.DataArray],
    key: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read each API series once for both conventions; retain no raw response."""
    months = month_ends(*COMPARISON_YEARS)
    # Non-nano pandas builds a second-resolution index from datetime64 values, which
    # stops the exact alignment against the nanosecond grid indexes below.
    time = pd.DatetimeIndex([month.last_day for month in months], dtype="datetime64[ns]")
    results, baseline = {}, {}
    for scale in SCALES:
        for index in ("spi", "spei", "eddi"):
            name = f"{index}_{scale}"
            print(f"reading Climate Engine {name}", file=sys.stderr)
            response = climate_engine_series(key, scale, index)
            points = parse_climate_engine_points(response["response"], index)
            if set(points) != set(CE_POINTS):
                raise RuntimeError(f"{name}: the API did not return exactly the requested points")
            theirs = xr.DataArray(
                np.stack([sample_at_month_ends(points[point], months) for point in CE_POINTS]),
                dims=("point", "time"),
                coords={"time": time},
            )
            cells = [
                [arrays[name].sel(x=lon, y=lat, method="nearest").sel(time=time) for lon, lat in CE_POINTS]
                for arrays in (sei, tukey)
            ]
            local = [xr.concat(selected, dim="point") for selected in cells]
            baseline[name] = comparison_metrics(local[0].values, theirs.values)
            results[name] = paired_metrics(local[0], local[1], theirs)
            results[name]["request"] = response["request"]
            results[name]["grid_cells"] = [[float(cell.x), float(cell.y)] for cell in cells[0]]
    return results, baseline


def calibration_rank_audit(dataset: xr.Dataset) -> dict[str, Any]:
    """Count sample sizes and tied calendar-month samples to qualify the rank expectation."""
    result = {}
    for scale in SCALES:
        for index, data in (("spi", dataset.precipitation), ("spei", dataset.precipitation - dataset.reference_et)):
            values = np.asarray(data.transpose("time", ...).values, dtype="float64")
            scaled = compute.prepare_scaled(
                values, scale, compute.Periodicity.monthly, clip_negatives=index == "spi", spatial_time_major=True
            )
            calibration = scaled[CALIBRATION_YEARS[0] - INPUT_YEARS[0] : CALIBRATION_YEARS[1] - INPUT_YEARS[0] + 1]
            counts = np.count_nonzero(~np.isnan(calibration), axis=0)
            n, frequency = np.unique(counts, return_counts=True)
            ordered = np.sort(calibration, axis=0)
            tied = np.any(ordered[1:] == ordered[:-1], axis=0)
            result[f"{index}_{scale}"] = {
                "sample_sizes": dict(zip(n.astype(str), frequency.astype(int).tolist(), strict=True)),
                "tied_calendar_month_samples": int(np.count_nonzero(tied)),
            }
    return result


def _pending_reference_b(reason: str) -> dict[str, Any]:
    """A reference B record that names why B is absent, with the configured timeout."""
    return {"status": "pending", "reason": reason, "http_timeout_seconds": HTTP_TIMEOUT_SECONDS}


def _reference_b(
    sei: dict[str, xr.DataArray], tukey: dict[str, xr.DataArray], original: dict[str, Any], skip: bool
) -> tuple[dict[str, Any], str | None]:
    """Read reference B, or return a pending record and no control result."""
    key = os.environ.get("CE_API_KEY", "").strip()
    if not key or skip:
        return _pending_reference_b("skipped" if skip else "CE_API_KEY is not set"), None
    try:
        results, baseline = followup_climate_engine(sei, tukey, key)
    except (TimeoutError, urllib.error.URLError, ClimateEngineTransportError) as error:
        # Keep reference A: a temporary provider failure is not a control failure.
        return _pending_reference_b(str(error) or type(error).__name__), None
    check_baseline(baseline, original["reference_b"]["metrics"])
    return results, CONTROL_TOLERANCE


def _published_manifest_sha(output_dir: Path) -> str | None:
    """The manifest checksum the published metrics name, or ``None`` when unreadable."""
    try:
        named = json.loads((output_dir / METRICS_FILENAME).read_text())[FOLLOWUP_KEY]["image_manifest"]["sha256"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return None
    return named if isinstance(named, str) else None


def _recovery_manifest(output_dir: Path) -> Path:
    """Copy the published manifest aside, unless the existing copy is the recoverable one.

    A retry after an interrupted publication must not overwrite the only manifest
    whose checksum matches the published metrics, so the copy is refreshed only when
    the published manifest is that one or no copy exists yet.
    """
    published = output_dir / MANIFEST_FILENAME
    previous = output_dir / f"{MANIFEST_FILENAME}.previous"
    if not published.exists():
        return previous
    named = _published_manifest_sha(output_dir)
    if named is None or hashlib.sha256(published.read_bytes()).hexdigest() == named or not previous.exists():
        shutil.copy2(published, previous)
    return previous


def _write_followup(output_dir: Path, original: dict[str, Any], results: dict[str, Any], manifest: Any) -> None:
    """Stage the manifest and merged metrics, then move the set into place."""
    manifest_bytes = gzip.compress(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode(), mtime=0)
    results["image_manifest"] = {
        "file": MANIFEST_FILENAME,
        "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "missing_version": {name: sum(row[SYSTEM_VERSION] is None for row in rows) for name, rows in manifest.items()},
    }
    original[FOLLOWUP_KEY] = results
    output_dir.mkdir(parents=True, exist_ok=True)  # NOSONAR (S8707) operator-chosen CLI output directory
    with tempfile.TemporaryDirectory(prefix=".tukey-", dir=output_dir) as directory:
        staging = Path(directory)
        (staging / MANIFEST_FILENAME).write_bytes(manifest_bytes)
        (staging / METRICS_FILENAME).write_text(json.dumps(original, indent=2, sort_keys=True, default=str) + "\n")
        # The manifest lands first, so keep the published one recoverable until the
        # metrics that name it are installed; an interruption between the two
        # replacements would otherwise leave metrics whose checksum has no manifest.
        previous = _recovery_manifest(output_dir)
        for name in (MANIFEST_FILENAME, METRICS_FILENAME):
            (staging / name).replace(output_dir / name)
        previous.unlink(missing_ok=True)
    print(f"wrote {output_dir / METRICS_FILENAME} ({FOLLOWUP_KEY})")


def run_tukey_followup(
    dataset: xr.Dataset,
    reference: xr.Dataset,
    anchor: dict[str, float],
    manifest: dict[str, Any],
    output_dir: Path,
    skip_climate_engine: bool,
) -> int:
    """Run the paired experiment and append results without replacing the original pilot."""
    original_path = Path(__file__).resolve().parents[1] / "docs/research/earthengine-pilot-results" / METRICS_FILENAME
    try:
        original = json.loads(original_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError("could not read the original pilot metrics; the baseline control cannot run") from error
    reference.load()
    sei = compute_indices(dataset)
    metrics, _ = compare(sei, reference)
    check_baseline(metrics, original["reference_a"])
    tukey = dict(sei)
    for scale in SCALES:
        for index, data in (("spi", dataset.precipitation), ("spei", dataset.precipitation - dataset.reference_et)):
            tukey[f"{index}_{scale}"] = tukey_index(data, scale, clip_negatives=index == "spi")
    # EDDI arrays are the unchanged control, not a second provider read or computation.
    for name in sei:
        if name.startswith("eddi") and not np.array_equal(sei[name], tukey[name], equal_nan=True):
            raise RuntimeError(f"EDDI control changed: {name}")
    window = slice("1981-01-01", "2024-12-31")
    results: dict[str, Any] = {
        "software": software_identity(),
        "acquired_utc": datetime.now(UTC).isoformat(),
        "pre_registration": "https://github.com/monocongo/climate_indices/issues/1571",
        "baseline_control": CONTROL_TOLERANCE_A,
        "collections": {"daily": DAILY_COLLECTION, "drought": DROUGHT_COLLECTION, **anchor},
        "method": {
            "position": "(min(count(calibration < value), n - 1) + 2/3) / (n + 1/3)",
            "ties": "minimum rank",
            "inverse_normal": "scipy.special.ndtri (same as SEI)",
            "minimum_calibration_values": compute.MIN_CALIBRATION_VALUES_FOR_EMPIRICAL,
            "alignment": "Matching a documented provider convention is method alignment, not tuning.",
        },
        "expected_calibration_bias_reduction": {str(n): expected_rank_reduction(n) for n in range(10, 37)},
        "calibration_rank_audit": calibration_rank_audit(dataset),
        "input_sha256": {
            name: hashlib.sha256(np.ascontiguousarray(array.values).tobytes()).hexdigest()
            for name, array in dataset.data_vars.items()
        },
        "reference_a": {
            name: paired_metrics(array.sel(time=window), tukey[name].sel(time=window), reference[band_for(name)])
            for name, array in sei.items()
        },
    }
    results["reference_b"], control_b = _reference_b(sei, tukey, original, skip_climate_engine)
    if control_b:
        results["baseline_control_b"] = control_b
    _write_followup(output_dir, original, results, manifest)
    return 0


def collection_revision(ee: Any, asset_id: str) -> str:
    """Revision of a catalog asset, so the run can be tied to the inputs it read.

    The legacy Earth Engine catalog exposes no ``version`` for these
    collections, so their ``updateTime`` is the strongest revision the provider
    publishes; the caller pairs it with :func:`input_checksum`.
    """
    asset = ee.data.getAsset(asset_id)
    return str(asset.get("version") or asset.get("updateTime") or "unknown")


def input_checksum(dataset: xr.Dataset) -> str:
    """SHA-256 over one input's band names, time steps and read values.

    The catalog assets identify live products, not immutable snapshots, so this
    digest is what lets a reader detect a later provider update that would
    change the recorded metrics.
    """
    digest = hashlib.sha256()
    for band in sorted(str(band) for band in dataset.data_vars):
        values = np.ascontiguousarray(dataset[band].values, dtype="<f8")
        steps = np.ascontiguousarray(dataset[band]["time"].values, dtype="datetime64[s]").astype("int64")
        digest.update(f"{band}:{values.shape}:".encode())
        digest.update(steps.tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _run_metrics_check(
    ours: dict[str, xr.DataArray],
    dataset: xr.Dataset,
    reference: xr.Dataset,
    revisions: dict[str, str],
    committed: dict[str, Any],
) -> int:
    """Report whether this run reads the committed run's inputs, then check the metrics library."""
    same = all(committed["collections"].get(name) == revision for name, revision in revisions.items())
    print(f"collection revisions {'match' if same else 'differ from'} the committed run")
    # a live catalog can change values under one revision
    for name, inputs in (("daily_input_sha256", dataset), ("drought_input_sha256", reference)):
        same = committed["collections"].get(name) == input_checksum(inputs)
        print(f"{name} {'matches' if same else 'differs from'} the committed run")
    return check_metrics_library(ours, reference, committed["reference_a"])


def _original_reference_b(ours: dict[str, xr.DataArray], skip: bool) -> dict[str, Any]:
    """Return the Climate Engine record, or why it is pending."""
    key = os.environ.get("CE_API_KEY", "").strip()
    if skip or not key:
        reason = "--skip-climate-engine was specified" if skip else "CE_API_KEY is not set"
        return {"status": "pending", "reason": reason}
    try:
        ce_metrics, ce_detail = compare_climate_engine(ours, key)
    except (TimeoutError, urllib.error.URLError, ClimateEngineTransportError) as error:
        # Keep reference A: a temporary provider failure is not a control failure.
        return _pending_reference_b(str(error) or type(error).__name__)
    return {
        "endpoint": CE_ENDPOINT,
        "points": [list(point) for point in CE_POINTS],
        "sampling": "last daily record on or before each month end, at most four days earlier",
        "metrics": ce_metrics,
        "detail": ce_detail,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the pilot and write every number the report cites."""
    parser = argparse.ArgumentParser(description="Climate Engine and Earth Engine cross-validation pilot")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/research/earthengine-pilot-results"),
        help="directory for the metrics JSON and difference maps",
    )
    parser.add_argument("--skip-climate-engine", action="store_true", help="run reference A only")
    parser.add_argument(
        "--spi-spei-position",
        choices=("sei", "tukey"),
        default="sei",
        help="tukey runs the paired #1571 follow-up; sei keeps the original pilot",
    )
    parser.add_argument(
        "--check-metrics-library",
        action="store_true",
        help="recompute reference A through intercomparison/metrics.py, compare, and write nothing",
    )
    arguments = parser.parse_args(argv)
    committed: dict[str, Any] = {}
    if arguments.check_metrics_library:
        if arguments.spi_spei_position != "sei":
            parser.error("--check-metrics-library reproduces the original pilot; drop --spi-spei-position tukey")
        committed = json.loads((arguments.output_dir / METRICS_FILENAME).read_text(encoding="utf-8"))

    quiet_library_logs()
    project = require_ee_project()
    ee = initialize_ee(project)
    if ee.Number(1).getInfo() != 1:  # fail fast, before any collection is read
        raise SystemExit("Earth Engine did not answer a trivial computation")
    revisions = {
        "daily_revision": collection_revision(ee, DAILY_COLLECTION),
        "drought_revision": collection_revision(ee, DROUGHT_COLLECTION),
    }

    daily_native = native_grid(ee.ImageCollection(DAILY_COLLECTION).limit(1))
    drought_native = native_grid(ee.ImageCollection(DROUGHT_COLLECTION).limit(1))
    if not grids_match(daily_native, drought_native):
        raise SystemExit(
            "the daily and precomputed collections do not share a grid, so comparing them would resample; "
            "fix the grid handling before trusting any difference"
        )
    grid = crop_grid_to_bbox(daily_native, PILOT_BBOX)
    manifest: dict[str, Any] | None = {} if arguments.spi_spei_position == "tukey" else None
    dataset = open_monthly_gridmet(ee, PILOT_BBOX, grid, manifest)
    reference, anchor = open_drought_reference(ee, month_ends(*COMPARISON_YEARS), grid, manifest)
    if manifest is not None:
        return run_tukey_followup(
            dataset, reference, anchor, manifest, arguments.output_dir, arguments.skip_climate_engine
        )
    ours = compute_indices(dataset)
    if arguments.check_metrics_library:
        return _run_metrics_check(ours, dataset, reference, revisions, committed)
    metrics, fields = compare(ours, reference)

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    # Stage every artifact, then move the set into place, so a failed run cannot
    # leave new maps beside the metrics JSON from an earlier run.
    staging = Path(tempfile.mkdtemp(prefix=".pilot-", dir=arguments.output_dir))
    payload: dict[str, Any] = {
        "software": software_identity(),
        "region": {"bbox": PILOT_BBOX, "crs": grid.get("crs"), "grid": "native gridMET 4 km"},
        "period": {
            "input_years": INPUT_YEARS,
            "calibration_years": CALIBRATION_YEARS,
            "comparison_years": COMPARISON_YEARS,
        },
        "method": {
            "ours": "SPI/SPEI: Distribution.empirical (SEI); EDDI: Tukey; per calendar month",
            "reference_a": "GRIDMET/DROUGHT, non-parametric, baseline 1981-2016, 5-day pentad",
            "scale_map": SCALES,
        },
        "collections": {
            "daily": DAILY_COLLECTION,
            "drought": DROUGHT_COLLECTION,
            "daily_input_sha256": input_checksum(dataset),
            "drought_input_sha256": input_checksum(reference),
            **revisions,
            **anchor,
        },
        "reference_a": metrics,
    }

    payload["reference_b"] = _original_reference_b(ours, arguments.skip_climate_engine)

    try:
        payload["difference_maps"] = plot_differences(fields, staging)
        output = staging / "pilot-metrics.json"
        output.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        for name in payload["difference_maps"]:
            (staging / name).replace(arguments.output_dir / name)
        output.replace(arguments.output_dir / output.name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(f"wrote {arguments.output_dir / output.name}", file=sys.stderr)
    frame = pd.DataFrame(metrics).T
    print(frame[["n", "bias", "mae", "rmse", "correlation", "max_abs_difference", "category_agreement"]].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
