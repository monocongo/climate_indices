"""T0 synthetic truth and stress-case generator (REFIMPL-11, issue 1613).

Truth cases are monthly accumulations drawn from a known distribution with a known probability
of zero ``p0``. Per ``docs/research/reference-papers/protocol.md`` (C2), the true index of ``x`` is
``ndtri(F(x))`` with ``F(x) = p0 + (1 - p0) * G(x)`` for ``x > 0``. The truth at ``x = 0`` is
stored as ``ndtri(p0)``; C2 excludes those observations through ``zero_mask``.

Replicate ``k`` draws from ``metrics.rng(seed, STREAM_SYNTHETIC, k)``, one uniform per month in
time order. The key is the replicate only, so cases share uniforms (common random numbers) and
a shorter record is a prefix of a longer one. Summaries across cases are therefore not
independent.

SciPy's quantile and distribution functions differ in the last bits between platforms. So that a
seed gives the same bytes everywhere, ``x`` is rounded to ``X_DECIMALS`` decimals, the truth is
computed from that rounded ``x`` (it stays the exact index of the value an implementation reads)
and is then rounded to ``TRUTH_DECIMALS`` decimals.

A truth case gives ``calibration_years`` as zero-based year offsets with the end excluded. A stress
case gives ``calibration`` as calendar years with both ends included.

Stress cases are inputs with the positions a robustness outcome is judged on
(``affected_mask``). ``expected`` and ``tolerance`` are pre-registered by REFIMPL-22 (issue 1624).

Usage:
    python intercomparison/synthetic.py write <out_dir>   # truth and stress arrays as .npy
    python intercomparison/synthetic.py manifest          # rewrite inputs/t0/manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import warnings
from collections.abc import Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy import stats
from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics  # noqa: E402

T0_DIR = Path(__file__).resolve().parent / "inputs" / "t0"
GRID_PATH = T0_DIR / "grid.json"
MANIFEST_PATH = T0_DIR / "manifest.json"

FAMILIES = {
    "gamma": stats.gamma,
    "pearson3": stats.pearson3,
    "fisk": stats.fisk,  # log-logistic
    "genextreme": stats.genextreme,  # SciPy's c is the negative of the usual GEV shape xi
    "lognorm": stats.lognorm,  # the misspecification family, unless a run fits lognormal (xclim can)
}
FIXED_LOCATION = ("gamma", "lognorm")  # two-parameter families: the oracle fits them with floc=0
MAX_REPLICATES = 1000  # a bound on the loop that grid.json drives
MIN_POSITIVE = 4  # the oracle does not fit a calendar month with fewer positive values
STRESS_FIRST_YEAR = 1951
STRESS_YEARS = 30
X_DECIMALS = 6
TRUTH_DECIMALS = 8
COUNT_KEYS = (
    "n_excluded",
    "n_truth_not_finite",
    "n_index_not_finite",
    "n_index_infinite",
    "n_months_unfitted",
    "n_months_fit_failed",
    "n_months_irregular",
)


# Truth cases


def load_grid(path: Path = GRID_PATH) -> dict[str, Any]:
    grid: dict[str, Any] = json.loads(path.read_text())
    return grid


def replicate_count(grid: Mapping[str, Any]) -> int:
    count = grid["replicates"]
    if not isinstance(count, int) or not 1 <= count <= MAX_REPLICATES:
        raise ValueError(f"replicates must be an integer from 1 to {MAX_REPLICATES}, got {count!r}")
    return count


def expand_cases(grid: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The base case of each family, then one factor at a time; ``p0`` only where it applies."""
    cases = []
    for family, spec in grid["families"].items():
        base = {
            "family": family,
            "shape_label": grid["base"]["shape_label"],
            "p0": grid["base"]["p0"],
            "n_years": grid["base"]["n_years"],
            "calibration_years": None,  # None is the full record
            "seasonal_amplitude": 0.0,
        }
        variants: list[tuple[str, dict[str, Any]]] = [("base", {})]
        variants += [
            (f"shape-{label}", {"shape_label": label}) for label in spec["shape"] if label != base["shape_label"]
        ]
        if spec["domain"] == "precipitation":
            variants += [(f"p0-{p0}", {"p0": p0}) for p0 in grid["sweeps"]["p0"]]
        variants += [(f"years-{n}", {"n_years": n}) for n in grid["sweeps"]["n_years"]]
        variants.append(("short-calibration", {"calibration_years": grid["sweeps"]["calibration_years"]}))
        variants.append(("seasonal", {"seasonal_amplitude": grid["sweeps"]["seasonal_amplitude"]}))
        for name, change in variants:
            case = {**base, **change}
            case["id"] = f"{family}-{name}"
            case["domain"] = spec["domain"]
            case["shape_name"] = spec["shape_name"]
            case["params"] = {**spec["params"], spec["shape_name"]: spec["shape"][case["shape_label"]]}
            case["calibration_years"] = case["calibration_years"] or [0, case["n_years"]]
            cases.append(case)
    return cases


def true_parameters(case: Mapping[str, Any], month: int) -> tuple[float, float, float]:
    """SciPy ``(shape, loc, scale)`` of the positive component in calendar month ``month`` (0 to 11)."""
    season = 1.0 + case["seasonal_amplitude"] * math.sin(2.0 * math.pi * month / 12.0)
    params = case["params"]
    scale = params["scale"] * season
    shape = params[case["shape_name"]]
    if case["family"] == "pearson3":
        # given as lower bound, skew and standard deviation; SciPy takes the mean as loc
        return shape, params["lower_bound"] + 2.0 * scale / shape, scale
    return shape, params.get("loc", 0.0), scale


def distribution(case: Mapping[str, Any], month: int) -> Any:
    """The frozen distribution of the positive component for calendar month ``month``."""
    shape, loc, scale = true_parameters(case, month)
    return FAMILIES[case["family"]](shape, loc=loc, scale=scale)


def generate(case: Mapping[str, Any], seed: int, replicate: int) -> dict[str, np.ndarray]:
    """One replicate: ``x``, ``truth`` and ``zero_mask``, each of shape ``(n_years, 12)``."""
    shape = (case["n_years"], 12)
    u = metrics.rng(seed, metrics.STREAM_SYNTHETIC, replicate).random(shape[0] * shape[1]).reshape(shape)
    p0 = case["p0"]
    zero_mask = u < p0
    x = np.zeros(shape)
    truth = np.empty(shape)
    for month in range(12):
        dist = distribution(case, month)
        positive = ~zero_mask[:, month]
        values = np.round(dist.ppf((u[positive, month] - p0) / (1.0 - p0)), X_DECIMALS)
        if case["domain"] == "precipitation" and np.any(values <= 0.0):
            raise ValueError(f"{case['id']}: a positive value rounds to zero at {X_DECIMALS} decimals")
        x[positive, month] = values
        truth[positive, month] = ndtri(p0 + (1.0 - p0) * dist.cdf(values))
        truth[~positive, month] = ndtri(p0)
    return {"x": x, "truth": np.round(truth, TRUTH_DECIMALS), "zero_mask": zero_mask}


def digest(*arrays: np.ndarray) -> str:
    """SHA-256 of the arrays' little-endian C-order bytes, in the order given."""
    sha = hashlib.sha256()
    for array in arrays:
        sha.update(np.ascontiguousarray(array, array.dtype.newbyteorder("<")).tobytes())
    return sha.hexdigest()


def case_digest(case: Mapping[str, Any], seed: int, replicates: int) -> str:
    drawn = (generate(case, seed, k) for k in range(replicates))
    return digest(*(array for one in drawn for array in (one["x"], one["truth"])))


# Oracle baseline


def _irregular(family: str, shape: float) -> bool:
    """Whether a fitted shape is one where the three-parameter likelihood is unbounded.

    The fitted density then diverges at its support bound, and the bound can collapse onto the
    most extreme calibration value: Pearson III with a gamma shape of 1 or less (|skew| >= 2),
    log-logistic with c below 1, GEV with SciPy's c above 1.
    """
    if family == "pearson3":
        return abs(shape) >= 2.0
    if family == "fisk":
        return shape < 1.0
    return family == "genextreme" and shape > 1.0


def oracle_index(case: Mapping[str, Any], x: np.ndarray, zero_mask: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """The index of an estimator that knows the family and fits it by full maximum likelihood.

    Each calendar month is fitted on the calibration years: ``p0`` as the share of zeros, the
    family by ``scipy.stats`` ``fit`` on the positive values. A month that cannot be fitted is NaN.
    The counts are calendar months of this one series: ``n_months_unfitted`` (fewer than ``MIN_POSITIVE`` positive
    values), ``n_months_fit_failed`` (the fit raised) and ``n_months_irregular`` (see
    ``_irregular``; those fits stay in the index).

    The optimizer starts at the true parameters. SciPy's default start does not reach a maximum
    for the shifted log-logistic: it ends below the likelihood of the truth. The three-parameter
    likelihoods also have no usable global maximum, so the optimizer is started next to the
    truth. It does not always stay there: ``n_months_irregular`` counts the fits that left for
    the unbounded region.
    """
    family = FAMILIES[case["family"]]
    fixed = {"floc": 0.0} if case["family"] in FIXED_LOCATION else {}
    first, end = case["calibration_years"]
    index = np.full(x.shape, np.nan)
    counts = {"n_months_unfitted": 0, "n_months_fit_failed": 0, "n_months_irregular": 0}
    for month in range(12):
        zeros = zero_mask[first:end, month]
        positive = x[first:end, month][~zeros]
        if positive.size < MIN_POSITIVE:
            counts["n_months_unfitted"] += 1
            continue
        p0 = zeros.mean()
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                shape, loc, scale = true_parameters(case, month)
                start = {"scale": scale} if fixed else {"loc": loc, "scale": scale}
                params = family.fit(positive, shape, **start, **fixed)
                z = ndtri(p0 + (1.0 - p0) * family.cdf(x[:, month], *params))
        except (ValueError, RuntimeError):  # scipy.stats.FitError is a RuntimeError
            counts["n_months_fit_failed"] += 1
            continue
        counts["n_months_irregular"] += int(_irregular(case["family"], params[0]))
        index[:, month] = np.where(zero_mask[:, month], ndtri(p0), z)
    return index, counts


def oracle_baseline(case: Mapping[str, Any], seed: int, replicates: int) -> dict[str, Any]:
    """Row 2 per replicate and row 3 across replicates, for the oracle, overall and by band."""
    results = []
    for k in range(replicates):
        one = generate(case, seed, k)
        index, fits = oracle_index(case, one["x"], one["zero_mask"])
        result = metrics.error_by_band(index.ravel(), one["truth"].ravel(), exclude=one["zero_mask"].ravel())
        infinite = int(np.count_nonzero(np.isinf(index) & ~one["zero_mask"]))  # part of n_index_not_finite
        results.append({**result, **fits, "n_index_infinite": infinite})

    def summarize(blocks: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            name: {key: _rounded(value) for key, value in metrics.replicate_summary([b[name] for b in blocks]).items()}
            for name in ("bias", "rmse", "max_abs_error")
        }

    return {
        "overall": summarize([r["overall"] for r in results]),
        "bands": [
            {"lower": band["lower"], **summarize([r["bands"][i] for r in results])}
            for i, band in enumerate(results[0]["bands"])
        ],
        "counts": {key: sum(r[key] for r in results) for key in COUNT_KEYS},
    }


def _rounded(value: float) -> float | int | None:
    """Six significant digits; the optimizer is not reproducible beyond that. NaN is null."""
    if isinstance(value, int):
        return value
    return float(f"{value:.6g}") if math.isfinite(value) else None


# Stress cases


def _months(rows: np.ndarray, month: int) -> np.ndarray:
    return rows.reshape(-1, 12)[:, month]  # a view: assigning to it edits ``rows``


def stress_cases(seed: int) -> Iterator[dict[str, Any]]:
    """The degenerate inputs. ``scale`` is the accumulation the ``affected_mask`` assumes."""
    n = STRESS_YEARS * 12

    def drawn(shape: float, scale: float, key: int, size: int) -> np.ndarray:
        u = metrics.rng(seed, metrics.STREAM_SYNTHETIC, key).random(size)
        return np.round(stats.gamma(shape, scale=scale).ppf(u), X_DECIMALS)

    base = drawn(2.0, 40.0, 0, n)
    july = 6
    july_mask = np.arange(n) % 12 == july
    everywhere = np.ones(n, bool)
    last_year = STRESS_FIRST_YEAR + STRESS_YEARS - 1

    def case(
        name: str,
        description: str,
        x: np.ndarray,
        mask: np.ndarray,
        *,
        calibration: tuple[int, int] = (STRESS_FIRST_YEAR, last_year),
        scale: int = 1,
        domain: str = "precipitation",
        frequency: str = "monthly",
    ) -> dict[str, Any]:
        return {
            "id": name,
            "description": description,
            "domain": domain,
            "frequency": frequency,
            "start": f"{STRESS_FIRST_YEAR}-01-01",
            "calibration": list(calibration),
            "scale": scale,
            "x": x,
            "affected_mask": mask,
        }

    def with_july(values: Any) -> np.ndarray:
        x = base.copy()
        _months(x, july)[:] = values
        return x

    def at(*positions: int) -> np.ndarray:
        mask = np.zeros(n, bool)
        mask[list(positions)] = True
        return mask

    yield case("zero-month", "Every July is zero.", with_july(0.0), july_mask)
    yield case("constant-month", "Every July is 50.", with_july(50.0), july_mask)
    one = np.zeros(STRESS_YEARS)
    one[12] = 30.0
    yield case("one-nonzero", "One July is 30, the others zero.", with_july(one), july_mask)
    few = np.full(STRESS_YEARS, np.nan)
    few[[3, 17]] = (20.0, 60.0)
    yield case("too-few-values", "Only two Julys are present.", with_july(few), july_mask)
    yield case(
        "exact-ties",
        "Julys take only the values 10, 20 and 30.",
        with_july(np.resize([10.0, 20.0, 30.0], STRESS_YEARS)),
        july_mask,
    )

    for name, description, gap, affected in (
        ("gap-interior", "One missing month inside the record; three windows contain it.", 100, (100, 101, 102)),
        ("gap-record-start", "The first month is missing.", 0, (0, 1, 2)),
        ("gap-record-end", "The last month is missing.", n - 1, (n - 1,)),
    ):
        x = base.copy()
        x[gap] = np.nan
        yield case(name, description, x, at(*affected), scale=3)

    for name, description, years in (
        ("calibration-outside", "The Calibration Period ends before the record starts.", (1901, 1930)),
        ("calibration-overlaps-start", "The Calibration Period starts before the record.", (1941, 1960)),
        ("calibration-short", "A ten-year Calibration Period inside the record.", (1961, 1970)),
    ):
        yield case(name, description, base.copy(), everywhere, calibration=years)

    shift = max(400.0, base.max() + 1.0)  # above every draw, whatever the seed
    negative = base - shift
    yield case(
        "water-balance-negative", "Every water balance is negative.", negative, everywhere, domain="water_balance"
    )
    mixed = base - 80.0
    _months(mixed, july)[:] -= shift
    yield case(
        "water-balance-negative-month",
        "Every July water balance is negative; other months have both signs.",
        mixed,
        july_mask,
        domain="water_balance",
    )

    early = (STRESS_FIRST_YEAR, STRESS_FIRST_YEAR + 19)
    spike = 25 * 12 + july
    for name, description, value in (
        (
            "above-calibration",
            "One July after the Calibration Period is ten times the record maximum.",
            10 * base.max(),
        ),
        ("below-calibration", "One July after the Calibration Period is 1e-6.", 1e-6),
    ):
        x = base.copy()
        x[spike] = value
        yield case(name, description, x, at(spike), calibration=early)

    dates = np.arange(f"{STRESS_FIRST_YEAR}-01-01", f"{last_year + 1}-01-01", dtype="datetime64[D]")
    daily = drawn(0.5, 6.0, 1, dates.size)
    month_day = (dates - dates.astype("datetime64[Y]")).astype(int)
    leap = (dates.astype("datetime64[M]").astype(int) % 12 == 1) & (month_day == 59)
    holds_leap_day = np.convolve(leap, np.ones(30, int))[: dates.size] > 0  # trailing 30-day windows
    yield case(
        "daily-leap-days",
        "Daily precipitation with its leap days; every 30-day window that holds one is affected.",
        daily,
        holds_leap_day,
        frequency="daily",
        scale=30,
    )

    for name, description, x in (
        ("magnitude-large", "Values multiplied by 1e12.", base * 1e12),
        ("magnitude-small", "Values multiplied by 1e-12.", base * 1e-12),
        ("float32", "The input is float32.", base.astype(np.float32)),
    ):
        yield case(name, description, x, everywhere)


# Command line


def _manifest_entry(args: tuple[dict[str, Any], int, int]) -> dict[str, Any]:
    case, seed, replicates = args
    return {**case, "sha256": case_digest(case, seed, replicates), "oracle": oracle_baseline(case, seed, replicates)}


def build_manifest(grid: Mapping[str, Any]) -> dict[str, Any]:
    seed, replicates = grid["seed"], replicate_count(grid)
    with ProcessPoolExecutor() as pool:
        truth = list(pool.map(_manifest_entry, [(case, seed, replicates) for case in expand_cases(grid)]))
    stress = [
        {
            **{k: v for k, v in case.items() if k not in ("x", "affected_mask")},
            "dtype": str(case["x"].dtype),
            "n": int(case["x"].size),
            "n_affected": int(case["affected_mask"].sum()),
            "sha256": digest(case["x"], case["affected_mask"]),
        }
        for case in stress_cases(seed)
    ]
    return {
        "seed": seed,
        "replicates": replicates,
        "protocol_version": metrics.PROTOCOL_VERSION,
        "generated_with": {"numpy": np.__version__, "scipy": scipy.__version__},
        "truth_cases": truth,
        "stress_cases": stress,
    }


def write_arrays(grid: Mapping[str, Any], out_dir: Path) -> None:
    """``truth/<id>-{x,truth,zero_mask}.npy`` of shape ``(replicates, n_years, 12)``, and stress arrays."""
    (out_dir / "truth").mkdir(parents=True, exist_ok=True)
    (out_dir / "stress").mkdir(exist_ok=True)
    replicates = replicate_count(grid)
    for case in expand_cases(grid):
        drawn = [generate(case, grid["seed"], k) for k in range(replicates)]
        for name in ("x", "truth", "zero_mask"):
            np.save(out_dir / "truth" / f"{case['id']}-{name}.npy", np.stack([d[name] for d in drawn]))
    for stress in stress_cases(grid["seed"]):
        for name in ("x", "affected_mask"):
            np.save(out_dir / "stress" / f"{stress['id']}-{name}.npy", stress[name])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("write").add_argument("out_dir", type=Path)
    sub.add_parser("manifest")
    args = parser.parse_args(argv)
    grid = load_grid()
    if args.command == "write":
        write_arrays(grid, args.out_dir)
    else:
        MANIFEST_PATH.write_text(json.dumps(build_manifest(grid), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
