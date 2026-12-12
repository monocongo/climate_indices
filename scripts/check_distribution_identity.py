"""Compare outputs before and after a distribution refactor (#1832, #1834).

``record`` runs fixed-seed cases through the public APIs and ``compute`` functions that use the families.
It stores a SHA-256 digest of each result. ``compare`` tests the recordings for exact equality.
Use the head version of this script for both recordings so they contain the same cases.
Use a new output file for each recording. Run these commands from the head checkout::

    recorder="$PWD/scripts/check_distribution_identity.py"
    (cd /path/to/base && uv run python "$recorder" record --out /path/to/before.json)
    uv run python "$recorder" record --out /path/to/after.json
    uv run python "$recorder" compare /path/to/before.json /path/to/after.json

Every case runs under NumPy's default floating-point policy and under ``np.errstate(all="ignore")``, which
the Rust kernels need, and with the Rust extension on and off. A case that raises is recorded by its
exception type and message, so a changed error is a difference too. ``record`` needs the extension
(``uv run maturin develop --release``) unless ``--pure-python`` is given. A NaN's payload is not compared:
any NaN hashes the same; the sign of a zero and every other bit are compared. The ``history`` text, the git
commit and the provenance record in a result's attributes are skipped, since they hold the time and the commit.

For #1834, ``compare`` flags the expected rounding differences in SPAI's Pearson scores when the Rust extension
runs under the all-ignore policy. The native Pearson tests in ``tests/test_spai.py`` check numerical agreement.
"""

from __future__ import annotations

import argparse
import dataclasses
import enum
import functools
import hashlib
import itertools
import json
import platform
import sys
import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import scipy
import xarray as xr

import climate_indices
from climate_indices import compute, lmoments, suitability
from climate_indices.drought import indices
from climate_indices.vocabulary import Distribution

MONTHLY = compute.Periodicity.monthly
START, CAL_START, CAL_END = 1981, 1991, 2015
WINDOW = (START, CAL_START, CAL_END)
GAMMA, PEARSON, LOGLOGISTIC, GEV, BETA, EMPIRICAL = (
    Distribution.gamma,
    Distribution.pearson,
    Distribution.loglogistic,
    Distribution.gev,
    Distribution.beta,
    Distribution.empirical,
)
SPAI_DISTRIBUTIONS = (Distribution.t_location_scale, PEARSON, Distribution.normal)
YEARS = 40
OUTPUT_SCALES = ("normal", "probability", "bounded")
ZERO_HANDLING = ("classic", "center_of_mass", "mean_zero")
#: Attributes that carry the time of the run or the checkout's commit, which no refactor should be held to.
VOLATILE = frozenset({"history", "climate_indices_git_commit", "climate_indices_provenance"})


def _precip(seed: int, shape: tuple[int, ...] = ()) -> np.ndarray:
    """Seasonal gamma monthly precipitation with exact zeros and a few missing values."""
    rng = np.random.default_rng(seed)
    season = np.tile(40.0 + 30.0 * np.sin(np.linspace(0, 2 * np.pi, 12, endpoint=False)), YEARS)
    values = rng.gamma(2.0, season.reshape((-1,) + (1,) * len(shape)) / 2.0, (YEARS * 12, *shape))
    values[rng.uniform(size=values.shape) < 0.08] = 0.0
    values[rng.uniform(size=values.shape) < 0.01] = np.nan
    return values


def _bounded(seed: int, shape: tuple[int, ...] = ()) -> np.ndarray:
    """A capacity-factor-like series with exact 0s and 1s."""
    rng = np.random.default_rng(seed)
    values = rng.uniform(0.02, 0.98, (YEARS * 12, *shape))
    values[rng.uniform(size=values.shape) < 0.05] = 0.0
    values[rng.uniform(size=values.shape) < 0.04] = 1.0
    return values


@functools.cache
def _inputs() -> dict[str, np.ndarray]:
    """The deterministic inputs, built once; ``_values`` hands each case a copy, since a kernel may write into it."""
    precip = _precip(11)
    season = 25.0 + 20.0 * np.sin(np.linspace(0, 2 * np.pi, 12, endpoint=False))
    pet = np.tile(season, YEARS) + np.random.default_rng(12).normal(0.0, 2.0, YEARS * 12)
    dry = _precip(13)
    dry[0::12] = 0.0  # every January is zero: the all-zero calendar step
    sparse = np.zeros(YEARS * 12)
    sparse[::17] = 3.0  # too few non-zero values for a Pearson fit: the gamma fall back
    grid = _precip(14, (2, 3))
    grid[:, 0, 0] = np.nan  # an all-missing cell
    return {
        "precip": precip,
        "precip32": precip.astype(np.float32),
        "pet": pet,
        "dry": dry,
        "sparse": sparse,
        "bounded": _bounded(15),
        "grid_bounded": _bounded(16, (2, 3)),
        "grid": grid,
        "grid_pet": np.tile(pet.reshape(-1, 1, 1), (1, 2, 3)),
        "masked": np.ma.masked_invalid(precip),
    }


def _digest_array(value: np.ndarray, update: Callable[[bytes], None]) -> None:
    """Feed an array's dtype, shape and bytes, or a masked array's mask and filled values."""
    if isinstance(value, np.ma.MaskedArray):
        update(b"masked")
        _digest(np.ma.getmaskarray(value), update)
        _digest(np.ma.filled(value, 0), update)
        return
    array = value
    if array.dtype.kind in "fc":
        array = np.where(np.isnan(array), np.nan, array)
    update(f"{array.dtype.str}{array.shape}".encode())
    update(np.ascontiguousarray(array).tobytes())


def _digest_named(pairs: Iterable[tuple[Any, Any]], update: Callable[[bytes], None]) -> None:
    """Feed each ``(name, item)`` as the name's text, then the item."""
    for name, item in pairs:
        update(str(name).encode())
        _digest(item, update)


def _fields(value: Any) -> list[tuple[str, Any]]:
    """A dataclass instance's ``(name, value)`` pairs, in field order."""
    return [(field.name, getattr(value, field.name)) for field in dataclasses.fields(value)]


def _entries(value: dict[Any, Any]) -> list[tuple[Any, Any]]:
    """A dict's pairs sorted by the text of the key, without the volatile attributes."""
    return [(key, value[key]) for key in sorted(value, key=str) if key not in VOLATILE]


def _digest_xarray(value: xr.Dataset | xr.DataArray, update: Callable[[bytes], None]) -> None:
    """Feed a Dataset's variables or a DataArray's values, with attributes and coordinates."""
    if isinstance(value, xr.Dataset):
        update(b"dataset")
        _digest_named(((name, value[name]) for name in sorted(value.variables, key=str)), update)
        _digest(dict(value.attrs), update)
        return
    update(f"dataarray{value.name}{value.dims}".encode())
    _digest(value.values, update)
    _digest(dict(value.attrs), update)
    for name in sorted(value.coords, key=str):
        coord = value.coords[name]  # not recursed into as a DataArray: its own coords include itself
        update(f"coord{name}{coord.dims}".encode())
        _digest(coord.values, update)
        _digest(dict(coord.attrs), update)


def _digest(value: Any, update: Callable[[bytes], None]) -> None:
    """Feed a canonical byte form of ``value`` to ``update``; raise on a type it does not know."""
    if isinstance(value, np.ndarray):
        _digest_array(value, update)
    elif isinstance(value, (xr.Dataset, xr.DataArray)):
        _digest_xarray(value, update)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        update(type(value).__name__.encode())
        _digest_named(_fields(value), update)
    elif isinstance(value, dict):
        _digest_named(_entries(value), update)
    elif isinstance(value, (tuple, list)):
        update(f"seq{len(value)}".encode())
        for item in value:
            _digest(item, update)
    elif isinstance(value, enum.Enum):
        update(str(value).encode())
    elif value is None or isinstance(value, (bool, int, float, str, np.generic)):
        update(repr(value).encode())
    else:
        raise TypeError(f"cannot hash a {type(value).__name__}")


def _outcome(case: Callable[[], Any]) -> str:
    """The SHA-256 of a case's result and warnings, or its exception."""
    sha = hashlib.sha256()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = case()
        except Exception as error:  # a raised error is an outcome to compare
            return f"error {type(error).__name__}: {error}"
    _digest(result, sha.update)  # outside the try: a result that cannot be hashed must stop the run
    _digest(sorted((w.category.__name__, str(w.message)) for w in caught), sha.update)
    return sha.hexdigest()


def _values(name: str) -> np.ndarray:
    """A fresh copy of a named input, since a kernel may write into it."""
    return _inputs()[name].copy()


def _folded(name: str) -> np.ndarray:
    """A named input folded to ``(years, periods, *cells)``."""
    block = _values(name)
    return block.reshape(YEARS, 12, *block.shape[1:])


def _cube(name: str) -> xr.DataArray:
    """A named input as a monthly DataArray, with a lat/lon grid when it has one."""
    array = _values(name)
    time = xr.date_range(f"{START}-01-01", periods=array.shape[0], freq="MS")
    dims, coords = ("time",), {"time": time}
    if array.ndim == 3:
        dims, coords = ("time", "lat", "lon"), {"time": time, "lat": [10.0, 20.0], "lon": [1.0, 2.0, 3.0]}
    return xr.DataArray(array, dims=dims, coords=coords, attrs={"units": "mm"})


Cases = dict[str, Callable[[], Any]]


def _spi_cases() -> Cases:
    handling_by_source = {
        "precip": ZERO_HANDLING,
        "dry": ZERO_HANDLING,
        "sparse": ZERO_HANDLING,
        "grid": ZERO_HANDLING,
        "precip32": ZERO_HANDLING,
        "masked": ("classic",),
    }
    cases: Cases = {}
    for source, handlings in handling_by_source.items():
        for distribution, output_scale, zero_handling in itertools.product((GAMMA, PEARSON), OUTPUT_SCALES, handlings):
            cases[f"spi/{source}/{distribution.value}/{output_scale}/{zero_handling}"] = (
                lambda s=source, d=distribution, o=output_scale, z=zero_handling: indices.spi(
                    _values(s),
                    3,
                    d,
                    *WINDOW,
                    MONTHLY,
                    output_scale=o,
                    zero_handling=z,
                    spatial_time_major=s == "grid",
                )
            )
    return cases


def _spei_cases() -> Cases:
    cases: Cases = {}
    for source, distribution, output_scale, scale in itertools.product(
        ("precip", "grid"), (GAMMA, PEARSON, LOGLOGISTIC, GEV), OUTPUT_SCALES, (1, 3)
    ):
        cases[f"spei/{source}/{distribution.value}/{output_scale}/{scale}"] = (
            lambda s=source, d=distribution, o=output_scale, k=scale: indices.spei(
                _values(s),
                _values("grid_pet" if s == "grid" else "pet"),
                k,
                d,
                MONTHLY,
                *WINDOW,
                output_scale=o,
                spatial_time_major=s == "grid",
            )
        )
    return cases


def _standardized_index_cases() -> Cases:
    cases: Cases = {}
    for distribution, output_scale, zero_handling in itertools.product(
        (GAMMA, PEARSON, LOGLOGISTIC, GEV, BETA, EMPIRICAL), OUTPUT_SCALES, ZERO_HANDLING
    ):
        source = "bounded" if distribution is BETA else "precip"
        cases[f"standardized_index/{source}/{distribution.value}/{output_scale}/{zero_handling}"] = (
            lambda s=source, d=distribution, o=output_scale, z=zero_handling: indices.standardized_index(
                _values(s), 3, d, *WINDOW, MONTHLY, output_scale=o, zero_handling=z, aggregation="mean"
            )
        )
    for zero_handling, (source, grid) in itertools.product(ZERO_HANDLING, (("bounded", False), ("grid_bounded", True))):
        cases[f"standardized_index/{source}/beta/{zero_handling}/placed"] = lambda s=source, g=grid, z=zero_handling: (
            indices.standardized_index(
                _values(s), 3, BETA, *WINDOW, MONTHLY, zero_handling=z, aggregation="mean", spatial_time_major=g
            )
        )
    return cases


def _fit_diagnostics_cases() -> Cases:
    pairs = (
        ("precip32", GAMMA),
        ("precip32", PEARSON),
        ("precip", GAMMA),
        ("sparse", PEARSON),
        ("precip", PEARSON),
        ("bounded", BETA),
        ("precip", LOGLOGISTIC),
        ("precip", GEV),
        ("precip", EMPIRICAL),
    )
    return {
        f"fit_diagnostics/{source}/{distribution.value}": (
            lambda s=source, d=distribution: indices.fit_diagnostics(_values(s), 3, d, *WINDOW, MONTHLY)
        )
        for source, distribution in pairs
    }


def _fit_and_standardize_cases() -> Cases:
    """The compute seam, on a folded ``(years, periods)`` block and a ``(years, periods, *cells)`` block."""
    cases: Cases = {}
    for source, distribution, output_scale in itertools.product(
        ("precip", "grid"), (GAMMA, PEARSON, LOGLOGISTIC, GEV, BETA, EMPIRICAL), OUTPUT_SCALES
    ):
        bounded = "bounded" if source == "precip" else "grid_bounded"
        data_source = bounded if distribution is BETA else source
        cases[f"fit_and_standardize/{source}/{distribution.value}/{output_scale}"] = (
            lambda s=data_source, d=distribution, o=output_scale: compute.fit_and_standardize(
                _folded(s), d, *WINDOW, MONTHLY, output_scale=o, fallback_to_gamma=d is PEARSON
            )
        )
    return cases


def _supplied_parameter_cases() -> Cases:
    """A fit's own parameters handed back, and a partial set that must be refused."""
    cases: Cases = {}
    for distribution in (GAMMA, PEARSON, LOGLOGISTIC, GEV, BETA):
        source = "bounded" if distribution is BETA else "precip"

        def supplied(d: Distribution = distribution, s: str = source) -> Any:
            block = _folded(s)
            fitted = compute.FittedDistribution.resolve(block, d, *WINDOW, MONTHLY)
            standardized = compute.fit_and_standardize(block, d, *WINDOW, MONTHLY, fitted.parameters)
            return standardized, fitted.parameters

        def partial(d: Distribution = distribution, s: str = source) -> Any:
            parameters = dict(compute.FittedDistribution.resolve(_folded(s), d, *WINDOW, MONTHLY).parameters)
            parameters.pop(next(key for key in parameters if key not in ("prob_zero", "prob_one")))
            return compute.fit_and_standardize(_folded(s), d, *WINDOW, MONTHLY, parameters)

        cases[f"fitting_params/{distribution.value}/supplied"] = supplied
        cases[f"fitting_params/{distribution.value}/partial"] = partial
    cases["fitting_params/empirical/refused"] = lambda: compute.fit_and_standardize(
        _folded("precip"), EMPIRICAL, *WINDOW, MONTHLY, {"alpha": np.ones(12)}
    )
    return cases


def _fitter_and_transform_cases() -> Cases:
    fitters = {
        "gamma_parameters": (compute.gamma_parameters, "precip"),
        "pearson_parameters": (compute.pearson_parameters, "precip"),
        "beta_parameters": (compute.beta_parameters, "bounded"),
        "loglogistic_parameters": (compute.loglogistic_parameters, "precip"),
        "gev_parameters": (compute.gev_parameters, "precip"),
    }
    transforms = {
        GAMMA: (compute.transform_fitted_gamma, "precip"),
        PEARSON: (compute.transform_fitted_pearson, "precip"),
        BETA: (compute.transform_fitted_beta, "bounded"),
        LOGLOGISTIC: (compute.transform_fitted_loglogistic, "precip"),
        GEV: (compute.transform_fitted_gev, "precip"),
        EMPIRICAL: (compute.transform_fitted_empirical, "precip"),
    }
    cases: Cases = {}
    for label, (function, source) in fitters.items():
        cases[f"{label}/{source}"] = lambda f=function, s=source: f(_values(s), *WINDOW, MONTHLY)
    for distribution, (function, source) in transforms.items():
        for output_scale in OUTPUT_SCALES:
            cases[f"transform_fitted/{distribution.value}/{output_scale}"] = (
                lambda f=function, s=source, o=output_scale: f(_values(s), *WINDOW, MONTHLY, output_scale=o)
            )
    return cases


def _fitted_distribution_cases() -> Cases:
    """The fitted-distribution seam: a fit resolved once, transformed, and diagnosed."""
    cases: Cases = {}
    for distribution in (GAMMA, PEARSON, LOGLOGISTIC, GEV, BETA, EMPIRICAL):
        source = "bounded" if distribution is BETA else "precip"

        def reuse(d: Distribution = distribution, s: str = source) -> Any:
            block = _folded(s)
            fitted = compute.FittedDistribution.resolve(block, d, *WINDOW, MONTHLY)
            return fitted.transform(block), fitted.parameters

        cases[f"fitted_distribution/{distribution.value}"] = reuse
    for distribution in (GAMMA, PEARSON):

        def diagnose(d: Distribution = distribution) -> Any:
            block = _folded("precip")
            return compute.FittedDistribution.resolve(block, d, *WINDOW, MONTHLY).diagnostics(block[10:35])

        cases[f"fitted_distribution/diagnostics/{distribution.value}"] = diagnose
    return cases


def _xarray_cases() -> Cases:
    cases: Cases = {}
    for source in ("precip", "grid"):
        pet = "grid_pet" if source == "grid" else "pet"
        for distribution in (GAMMA, PEARSON):
            cases[f"xarray/spi/{source}/{distribution.value}"] = lambda s=source, d=distribution: climate_indices.spi(
                _cube(s), 3, d
            )
            cases[f"xarray/fit_diagnostics/{source}/{distribution.value}"] = lambda s=source, d=distribution: (
                climate_indices.fit_diagnostics(_cube(s), 3, d)
            )
        for distribution in (GAMMA, LOGLOGISTIC, GEV):
            cases[f"xarray/spei/{source}/{distribution.value}"] = lambda s=source, p=pet, d=distribution: (
                climate_indices.spei(_cube(s), _cube(p), 3, d)
            )
        for distribution in (GAMMA, PEARSON, EMPIRICAL):
            cases[f"xarray/standardized_index/{source}/{distribution.value}"] = lambda s=source, d=distribution: (
                climate_indices.standardized_index(_cube(s), 3, d)
            )
    return cases


def _suitability_cases() -> Cases:
    """Suitability reads the same table through FittedDistribution and _PARAMETER_KEYS."""
    return {
        f"suitability/{index}": lambda i=index: suitability.compare_distributions(
            _values("precip"),
            3,
            index=i,
            data_start_year=START,
            calibration_year_initial=CAL_START,
            calibration_year_final=CAL_END,
            periodicity=MONTHLY,
            pet_mm=_values("pet") if i == "spei" else None,
            n_bootstrap=0,
        )
        for index in ("spi", "spei")
    }


def _spai_parameters(distribution: Distribution) -> dict[str, Any]:
    """A complete supplied SPAI set: the Calibration Period's period means and fixed distribution parameters."""
    mean = np.nanmean(_folded("precip")[CAL_START - START : CAL_END - START + 1], axis=0)
    parameters: dict[str, Any] = {"mean": mean, "loc": 0.5, "scale": 30.0}
    if distribution is PEARSON:
        parameters["skew"] = 1.2
    if distribution is Distribution.t_location_scale:
        parameters["df"] = 6.0
    return parameters


def _spai_pearson_fallback(source: str, output_scale: compute.OutputScale) -> np.ndarray:
    """SPAI-Pearson fitted with every other column's L-moment fit failed, so those columns fall back to zero skew."""
    real_fit = lmoments.fit_spatial

    def fail_every_other_column(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        locs, scales, skews, fitted = real_fit(values)
        failed = fitted.copy()
        failed[::2] = False
        return locs, scales, skews, failed

    with patch.object(lmoments, "fit_spatial", new=fail_every_other_column):
        return indices.spai(
            _values(source),
            3,
            PEARSON,
            *WINDOW,
            MONTHLY,
            spatial_time_major=source == "grid",
            output_scale=output_scale,
        )


def _spai_cases() -> Cases:
    """SPAI's three families, fitted and supplied, on a series and a grid, through NumPy and xarray (#1834)."""
    cases: Cases = {}
    for source, distribution, output_scale, supplied in itertools.product(
        ("precip", "grid"), SPAI_DISTRIBUTIONS, OUTPUT_SCALES, (False, True)
    ):
        route = "supplied" if supplied else "fitted"
        cases[f"spai/{source}/{distribution.value}/{output_scale}/{route}"] = (
            lambda s=source, d=distribution, o=output_scale, p=supplied: indices.spai(
                _values(s),
                3,
                d,
                *WINDOW,
                MONTHLY,
                fitting_params=_spai_parameters(d) if p else None,
                spatial_time_major=s == "grid",
                output_scale=o,
            )
        )
    for source, output_scale in itertools.product(("precip", "grid"), OUTPUT_SCALES):
        cases[f"spai/{source}/pearson/{output_scale}/fallback"] = lambda s=source, o=output_scale: (
            _spai_pearson_fallback(s, o)
        )
    for source, distribution, supplied in itertools.product(("precip", "grid"), SPAI_DISTRIBUTIONS, (False, True)):
        route = "supplied" if supplied else "fitted"
        cases[f"xarray/spai/{source}/{distribution.value}/{route}"] = lambda s=source, d=distribution, p=supplied: (
            climate_indices.spai(
                _cube(s),
                3,
                d,
                calibration_year_initial=CAL_START,
                calibration_year_final=CAL_END,
                fitting_params=_spai_parameters(d) if p else None,
            )
        )
    return cases


def _cases() -> Cases:
    """Every case, by name. Each takes its own copy of the inputs, since a kernel may write into them."""
    return {
        **_spi_cases(),
        **_spei_cases(),
        **_standardized_index_cases(),
        **_fit_diagnostics_cases(),
        **_fit_and_standardize_cases(),
        **_supplied_parameter_cases(),
        **_fitter_and_transform_cases(),
        **_fitted_distribution_cases(),
        **_xarray_cases(),
        **_suitability_cases(),
        **_spai_cases(),
    }


def _variants() -> list[tuple[str, str]]:
    return [(policy, native) for policy in ("default", "ignore") for native in ("on", "off")]


def record(out: Path, *, pure_python: bool) -> int:
    """Run every case under every policy and backend and write the digests to ``out``."""
    extension = compute._native is not None
    if not extension and not pure_python:
        print("The Rust extension is not built (uv run maturin develop --release); pass --pure-python to go without.")
        return 2
    cases = _cases()
    results: dict[str, str] = {}
    switch = compute._native
    try:
        for policy, native in _variants():
            if native == "on" and not extension:
                continue
            compute._native = switch if native == "on" else None
            with np.errstate(all="ignore") if policy == "ignore" else np.errstate(all="warn", under="ignore"):
                for name, case in cases.items():
                    results[f"{name}|policy={policy}|native={native}"] = _outcome(case)
    finally:
        compute._native = switch
    report = {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "xarray": xr.__version__,
            "package": str(Path(climate_indices.__file__).parent),
            "extension": extension,
        },
        "results": results,
    }
    try:
        # S8707: the operator selects --out. Exclusive creation preserves existing files.
        with out.open("x", encoding="utf-8") as handle:  # NOSONAR (S8707)
            json.dump(report, handle, indent=1, sort_keys=True)
    except OSError as error:
        print(f"Cannot write recording to {out}: {error}", file=sys.stderr)
        return 2
    errors = sum(value.startswith("error") for value in results.values())
    print(f"Recorded {len(results)} results ({errors} raised) from {report['environment']['package']} to {out}")
    return 0


#: What must match for two recordings to be comparable; a difference there looks like a regression but is not.
_ENVIRONMENT = {"python": str, "platform": str, "numpy": str, "scipy": str, "xarray": str, "extension": bool}


def _load(path: Path) -> dict[str, Any] | None:
    """The recording at ``path``, or ``None`` after saying why it cannot be read."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))  # NOSONAR (S8707)
        if not isinstance(report["environment"], dict) or not isinstance(report["results"], dict):
            raise TypeError("environment and results must be objects")
        if not all(isinstance(digest, str) for digest in report["results"].values()):
            raise TypeError("every result must be a string")
        missing = [key for key in _ENVIRONMENT if key not in report["environment"]]
        if missing:
            raise ValueError(f"environment lacks {', '.join(missing)}")
        for key, field_type in _ENVIRONMENT.items():
            if not isinstance(report["environment"][key], field_type):
                raise TypeError(f"environment field {key!r} must be {field_type.__name__}")
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
        print(f"{path} is not a recording: {type(error).__name__}: {error}")
        return None
    return report


def compare(first: Path, second: Path) -> int:
    """0 when two recordings hold the same cases with the same digests, 1 for a difference, 2 for no data."""
    reports = [_load(path) for path in (first, second)]
    if reports[0] is None or reports[1] is None:
        return 2
    left, right = reports[0]["results"], reports[1]["results"]
    if not left or not right:
        print("A recording holds no results.")
        return 2
    unlike = [key for key in _ENVIRONMENT if reports[0]["environment"][key] != reports[1]["environment"][key]]
    if unlike:
        print(f"The recordings differ in {', '.join(unlike)}, so they are not comparable.")
        return 2
    different = sorted(name for name in left.keys() & right.keys() if left[name] != right[name])
    only = sorted(left.keys() ^ right.keys())
    for name in different[:25]:
        print(f"DIFFERENT {name!r}\n  {first}: {left[name][:100]!r}\n  {second}: {right[name][:100]!r}")
    for name in only[:25]:
        print(f"ONLY IN ONE {name!r}")
    same = left.keys() & right.keys()
    raised = sum(left[name].startswith("error ") for name in same if left[name] == right[name])
    print(
        f"{len(same) - len(different)} of {len(left.keys() | right.keys())} cases identical, {raised} of them the same raised error"
    )
    return 1 if different or only else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    recorder = commands.add_parser("record", help="run every case and store its digest")
    recorder.add_argument("--out", type=Path, required=True)
    recorder.add_argument("--pure-python", action="store_true", help="allow a build without the Rust extension")
    comparer = commands.add_parser("compare", help="test two recordings for equality")
    comparer.add_argument("first", type=Path)
    comparer.add_argument("second", type=Path)
    arguments = parser.parse_args(argv)
    if arguments.command == "record":
        return record(arguments.out, pure_python=arguments.pure_python)
    return compare(arguments.first, arguments.second)


if __name__ == "__main__":
    raise SystemExit(main())
