"""Measure how often spei's free-location gamma ML fit is ill-conditioned (#1734).

Evaluates ``spei`` 0.8.3's default free-location gamma maximum-likelihood fit
(``prob_zero=True``, calendar-month grouping, whole-record fit) for SPI-1, SPI-3,
and SPI-12 on:

1. The pinned De Bilt monthly precipitation record (``DEBILT.csv``, read from
   stdin, verified by SHA-256 before invoking the comparator environment, and
   resampled to monthly totals inside that locked environment).
2. All 344 CONUS climate divisions in ``tests/fixture/palmer/`` (``T1/precip``,
   1,536 monthly values in inches, 1895-01 to 2022-12, verified against
   ``intercomparison/inputs/t1/checksums.json``).
3. A 32-division stride (every 11th division) comparing native inches against
   millimetres (``* 25.4``) to check scale-conversion sensitivity.

For every calendar-month fit, the script records the fitted shape, location,
scale, fitted-to-sample standard-deviation ratio, log-likelihood relative to
the closed-form normal MLE (the ``shape -> inf`` limit of a three-parameter
gamma), sensitivity to a deterministic ``1e-14`` relative input perturbation
(preserving exact zeros), non-finite/mask-mismatch counts, and — for SPI-3 and
SPI-12 — sensitivity to direct window summation versus pandas' running
``rolling().sum()``.

Run with the pinned De Bilt CSV on stdin (not committed; MIT-licensed in
``martinvonk/spei``):

``uv run --locked python scripts/measure_spei_gamma_conditioning.py < DEBILT.csv``

The first run builds ``intercomparison/adapters/vonk_spei/.venv`` from its
``uv.lock`` (network needed if not already cached).
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import importlib
import io
import json
import os
import platform
import signal
import subprocess  # nosec B404 # Only uv runs, with module-built arguments and no shell.
import sys
from contextlib import suppress
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import scipy.stats as scs

DEBILT_SHA256 = "d6aba6e088e917f1e371eeb807cdc16438af5f6c20f41c38034c05af1d2fa9ff"
DEBILT_COLUMN = "Prec [m/d] 260_DEBILT"
SCALES: tuple[int, ...] = (1, 3, 12)
SHAPE_RIDGE_THRESHOLD = 50.0
SHAPE_IRREGULAR_THRESHOLD = 1.0
LL_STALL_MARGIN = 1.0
SD_RATIO_TOLERANCE = 0.15
REL_EPS = 1e-14
SEED = 1734
UNIT_CHECK_STRIDE = 11
EXPECTED_PALMER_DIVISIONS = 344
EXPECTED_PALMER_MONTHS = 1536
USDM_EDGES: tuple[float, ...] = (-2.0, -1.6, -1.3, -0.8, -0.5)
PRECIP_FILE = "precips.npy"

ROOT = Path(__file__).resolve().parents[1]
PALMER_DIR = ROOT / "tests" / "fixture" / "palmer"
T1_CHECKSUMS = ROOT / "intercomparison" / "inputs" / "t1" / "checksums.json"
VONK_SPEI_PROJECT = ROOT / "intercomparison" / "adapters" / "vonk_spei"


def unit_seed(unit_name: str) -> int:
    """Derive a deterministic 32-bit integer seed from a unit name."""
    return int.from_bytes(hashlib.sha256(unit_name.encode("utf-8")).digest()[:4], "big")


def subset_digest(files: dict[Path, bytes], *, root: Path = ROOT) -> str:
    """Compute the T1 subset SHA-256 (matching ``tests/test_input_tiers.py``)."""
    entries = sorted((path.relative_to(root).as_posix(), data) for path, data in files.items())
    listing = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in entries)
    return hashlib.sha256(listing.encode("utf-8")).hexdigest()


def perturb_relative(
    values: np.ndarray,
    unit_name: str,
    *,
    rel_eps: float = REL_EPS,
    seed: int = SEED,
) -> np.ndarray:
    """Apply a deterministic relative perturbation in ``[-rel_eps, +rel_eps]``.

    Multiplying by ``1 + u`` preserves exact ``0.0`` values (so zero-mass counts
    ``p0 = n0 / n`` cannot flip) and preserves ``NaN`` entries.
    """
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(np.random.PCG64(np.random.SeedSequence([seed, unit_seed(unit_name)])))
    noise = rng.uniform(-rel_eps, rel_eps, size=arr.shape)
    return arr * (1.0 + noise)


def usdm_category(values: np.ndarray) -> np.ndarray:
    """Classify normal-scale SPI values into the protocol's six USDM classes.

    Uses the upper-inclusive boundary rule from ``protocol.md``:
    ``0`` (none, ``> -0.5``), ``1`` (D0, ``(-0.8, -0.5]``), ``2`` (D1),
    ``3`` (D2), ``4`` (D3), ``5`` (D4, ``<= -2.0``). Non-finite values return ``-1``.
    """
    arr = np.asarray(values, dtype=np.float64)
    codes = np.full(arr.shape, -1, dtype=np.int8)
    finite = np.isfinite(arr)
    # searchsorted(..., side="left") returns 0 for <= -2.0, ..., 5 for > -0.5.
    idx = np.searchsorted(USDM_EDGES, arr[finite], side="left")
    codes[finite] = (len(USDM_EDGES) - idx).astype(np.int8)
    return codes


def count_usdm_class_changes(a: np.ndarray, b: np.ndarray) -> int:
    """Count finite pairs whose six-class USDM drought category differs."""
    both = np.isfinite(a) & np.isfinite(b)
    if not np.any(both):
        return 0
    return int(np.count_nonzero(usdm_category(a[both]) != usdm_category(b[both])))


def _clean_float(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _finite_value(row: dict[str, Any], key: str) -> bool:
    """Return whether ``row[key]`` is present and finite."""
    return row.get(key) is not None and bool(np.isfinite(row[key]))


def _share(count: int, total: int) -> float | None:
    return round(count / total, 6) if total else None


def summarize_regime(
    rows: list[dict[str, Any]],
    diff_key: str,
    class_change_key: str,
    shape_pert_key: str = "shape_pert",
) -> dict[str, Any]:
    """Summarize perturbation sensitivity across a subset of calendar-month fits."""
    valid = [row for row in rows if _finite_value(row, diff_key)]
    count = len(valid)
    if count == 0:
        return {
            "count": 0,
            "median": None,
            "p90": None,
            "p95": None,
            "max": None,
            "worst_case": None,
            "above_1e-6": 0,
            "share_above_1e-6": None,
            "above_1e-3": 0,
            "share_above_1e-3": None,
            "above_5e-3": 0,
            "share_above_5e-3": None,
            "above_1e-2": 0,
            "share_above_1e-2": None,
            "fits_with_usdm_class_change": 0,
            "months_with_usdm_class_change": 0,
        }
    diffs = np.array([float(row[diff_key]) for row in valid], dtype=np.float64)
    worst_idx = int(np.argmax(diffs))
    worst = valid[worst_idx]
    changes = [int(row.get(class_change_key, 0)) for row in valid]
    raw_shape_pert = worst.get(shape_pert_key)
    shape_pert = _clean_float(float(raw_shape_pert)) if raw_shape_pert is not None else None
    raw_sd_ratio = worst.get("sd_ratio")
    sd_ratio = _clean_float(float(raw_sd_ratio)) if raw_sd_ratio is not None else None
    return {
        "count": count,
        "median": float(np.median(diffs)),
        "p90": float(np.percentile(diffs, 90)),
        "p95": float(np.percentile(diffs, 95)),
        "max": float(diffs[worst_idx]),
        "worst_case": {
            "unit": worst["unit"],
            "month": int(worst["month"]),
            "shape": float(worst["shape"]),
            "shape_perturbed": shape_pert,
            "sd_ratio": sd_ratio,
            "ll_gap_norm": _clean_float(float(worst.get("ll_gap_norm", float("nan")))),
        },
        "above_1e-6": int(np.count_nonzero(diffs > 1e-6)),
        "share_above_1e-6": round(float(np.mean(diffs > 1e-6)), 6),
        "above_1e-3": int(np.count_nonzero(diffs > 1e-3)),
        "share_above_1e-3": round(float(np.mean(diffs > 1e-3)), 6),
        "above_5e-3": int(np.count_nonzero(diffs > 5e-3)),
        "share_above_5e-3": round(float(np.mean(diffs > 5e-3)), 6),
        "above_1e-2": int(np.count_nonzero(diffs > 1e-2)),
        "share_above_1e-2": round(float(np.mean(diffs > 1e-2)), 6),
        "fits_with_usdm_class_change": sum(1 for c in changes if c > 0),
        "months_with_usdm_class_change": sum(changes),
    }


def _extreme_row(
    rows: list[dict[str, Any]],
    key: str,
    *,
    find_max: bool,
) -> dict[str, Any] | None:
    valid = [row for row in rows if _finite_value(row, key)]
    if not valid:
        return None
    chosen = max(valid, key=lambda r: float(r[key])) if find_max else min(valid, key=lambda r: float(r[key]))
    raw_sd = chosen.get("sd_ratio")
    return {
        "value": float(chosen[key]),
        "unit": chosen["unit"],
        "month": int(chosen["month"]),
        "shape": float(chosen["shape"]),
        "sd_ratio": _clean_float(float(raw_sd)) if raw_sd is not None else None,
        "ll_gap_norm": _clean_float(float(chosen.get("ll_gap_norm", float("nan")))),
    }


def _regime_summaries(
    regimes: dict[str, list[dict[str, Any]]],
    diff_key: str,
    class_change_key: str,
    shape_pert_key: str = "shape_pert",
) -> dict[str, Any]:
    return {
        regime: summarize_regime(rows, diff_key, class_change_key, shape_pert_key) for regime, rows in regimes.items()
    }


def _summarize_scale(sub: list[dict[str, Any]], *, scale: int, n_units: int) -> dict[str, Any]:
    """Summarize one timescale's calendar-month fits by shape regime."""
    total = len(sub)
    ridge = [row for row in sub if float(row["shape"]) > SHAPE_RIDGE_THRESHOLD]
    interior = [row for row in sub if SHAPE_IRREGULAR_THRESHOLD <= float(row["shape"]) <= SHAPE_RIDGE_THRESHOLD]
    irregular = [row for row in sub if float(row["shape"]) < SHAPE_IRREGULAR_THRESHOLD]
    le_ridge = [row for row in sub if float(row["shape"]) <= SHAPE_RIDGE_THRESHOLD]
    regimes = {
        "all": sub,
        "shape_gt_50": ridge,
        "shape_le_50": le_ridge,
        "shape_1_to_50": interior,
        "shape_lt_1": irregular,
    }
    stalled = [row for row in sub if _finite_value(row, "ll_gap_norm") and float(row["ll_gap_norm"]) < -LL_STALL_MARGIN]
    bad_sd = [
        row for row in sub if _finite_value(row, "sd_ratio") and abs(float(row["sd_ratio"]) - 1.0) > SD_RATIO_TOLERANCE
    ]
    shape_gt_100 = sum(1 for row in sub if float(row["shape"]) > 100.0)
    shape_gt_500 = sum(1 for row in sub if float(row["shape"]) > 500.0)

    summary: dict[str, Any] = {
        "total_fits": total,
        "units_total": n_units,
        "shape_gt_50": len(ridge),
        "share_shape_gt_50": _share(len(ridge), total),
        "shape_gt_100": shape_gt_100,
        "share_shape_gt_100": _share(shape_gt_100, total),
        "shape_gt_500": shape_gt_500,
        "share_shape_gt_500": _share(shape_gt_500, total),
        "shape_lt_1": len(irregular),
        "share_shape_lt_1": _share(len(irregular), total),
        "stalled_ll_below_norm_by_1": len(stalled),
        "share_stalled": _share(len(stalled), total),
        "stalled_with_shape_gt_50": sum(1 for row in stalled if float(row["shape"]) > SHAPE_RIDGE_THRESHOLD),
        "sd_ratio_off_by_15pct": len(bad_sd),
        "max_sd_ratio": _extreme_row(sub, "sd_ratio", find_max=True),
        "min_ll_gap_norm": _extreme_row(sub, "ll_gap_norm", find_max=False),
        "non_finite_excluded_rel1e14": sum(int(row.get("non_finite_rel1e14", 0)) for row in sub),
        "mask_mismatch_rel1e14": sum(int(row.get("mask_mismatch_rel1e14", 0)) for row in sub),
        "units_with_shape_gt_50": len({row["unit"] for row in ridge}),
        "units_with_shape_gt_50_and_rel1e14_gt_5e-3": len(
            {
                row["unit"]
                for row in ridge
                if row.get("max_diff_rel1e14") is not None and float(row["max_diff_rel1e14"]) > 5e-3
            }
        ),
        "units_with_stalled_fit": len({row["unit"] for row in stalled}),
        "units_with_shape_lt_1": len({row["unit"] for row in irregular}),
        "rel1e14": _regime_summaries(regimes, "max_diff_rel1e14", "usdm_changes_rel1e14"),
    }
    if scale > 1:
        accum_diffs = [
            float(row["max_accum_diff_direct"]) for row in sub if _finite_value(row, "max_accum_diff_direct")
        ]
        summary["non_finite_excluded_direct"] = sum(int(row.get("non_finite_direct", 0)) for row in sub)
        summary["mask_mismatch_direct"] = sum(int(row.get("mask_mismatch_direct", 0)) for row in sub)
        summary["max_accum_diff_direct"] = max(accum_diffs) if accum_diffs else None
        summary["direct_sum"] = _regime_summaries(regimes, "max_diff_direct", "usdm_changes_direct", "shape_direct")
    return summary


def summarize_dataset(rows: list[dict[str, Any]], *, n_units: int) -> dict[str, Any]:
    """Summarize prevalence and perturbation sensitivity by timescale and shape regime."""
    errors = [row for row in rows if "error" in row]
    ok = [row for row in rows if "error" not in row]
    by_scale = {
        str(scale): _summarize_scale([row for row in ok if int(row["scale"]) == scale], scale=scale, n_units=n_units)
        for scale in SCALES
    }
    return {"errors": errors, "by_scale": by_scale}


def _series_months(series: pd.Series) -> np.ndarray:
    """Return calendar-month integers (1..12) for a DatetimeIndex-backed Series."""
    return np.asarray(pd.DatetimeIndex(series.index).month, dtype=np.int8)


def _fit_spei_gamma(
    monthly: pd.Series,
    scale: int,
    *,
    verify_spi: bool = False,
) -> tuple[pd.Series, dict[int, tuple[float, float, float]]]:
    """Run spei's default free-location gamma fit and return scores plus parameters."""
    spei_mod = importlib.import_module("spei")
    si_cls = importlib.import_module("spei.si").SI

    options: dict[str, Any] = {"dist": scs.gamma, "prob_zero": True, "timescale": scale, "fit_freq": "MS"}
    fit = si_cls(monthly, **options, fit_window=0, fit_method="MLE", normal_scores_transform=False, agg_func="sum")
    fit.fit_distribution()
    out = cast(pd.Series, fit.norm_ppf())
    if verify_spi:
        direct_spi = spei_mod.spi(monthly, **options)
        if not out.equals(direct_spi):
            raise ValueError(f"SI.norm_ppf() differs from spei.spi() at scale={scale}")
    months = _series_months(out)
    params: dict[int, tuple[float, float, float]] = {}
    for month in range(1, 13):
        positions = np.flatnonzero(months == month)
        if len(positions) == 0:
            raise ValueError(f"missing calendar month {month} in spei output at scale={scale}")
        dist = fit.get_dist(out.index[int(positions[0])])
        params[month] = (float(dist.pars[0]), float(dist.loc), float(dist.scale))
    return out, params


def _pair_diagnostics(a: np.ndarray, b: np.ndarray) -> tuple[float | None, int, int, int]:
    """Return ``(max_abs_diff, usdm_changes, non_finite_excluded, mask_mismatch)``."""
    fin_a = np.isfinite(a)
    fin_b = np.isfinite(b)
    both = fin_a & fin_b
    non_finite_excluded = int(np.count_nonzero(~both))
    mask_mismatch = int(np.count_nonzero(fin_a ^ fin_b))
    max_diff = float(np.max(np.abs(a[both] - b[both]))) if both.any() else None
    changes = count_usdm_class_changes(a, b)
    return max_diff, changes, non_finite_excluded, mask_mismatch


def _error_row(name: str, scale: int, stage: str, exc: Exception) -> dict[str, Any]:
    return {"unit": name, "scale": scale, "error": f"{stage}: {type(exc).__name__}: {exc}"}


def _direct_window_sums(series: pd.Series, scale: int) -> pd.Series:
    """Sum each ``scale``-month window directly, without pandas' running sum."""
    arr = series.to_numpy()
    direct_vals = np.full(len(arr), np.nan)
    for i in range(scale - 1, len(arr)):
        direct_vals[i] = float(np.sum(arr[i - scale + 1 : i + 1]))
    return pd.Series(direct_vals, index=series.index, dtype=float).dropna()


def _accumulation_diff(x_roll: np.ndarray, x_dir: np.ndarray) -> float | None:
    if len(x_roll) == len(x_dir) and len(x_roll) > 0:
        return float(np.max(np.abs(x_roll - x_dir)))
    return None


def _fit_quality(x: np.ndarray, shape: float, loc: float, sc: float) -> dict[str, Any]:
    """Use sample SD (n-1) for the ratio and MLE SD (n) for the normal likelihood."""
    sample_sd = float(np.std(x, ddof=1))
    sd_ddof0 = float(np.std(x, ddof=0))
    fitted_sd = float(np.sqrt(shape) * sc)
    ll_gamma = float(scs.gamma.logpdf(x, shape, loc=loc, scale=sc).sum())
    ll_norm = float(scs.norm.logpdf(x, loc=float(np.mean(x)), scale=sd_ddof0).sum()) if sd_ddof0 > 0 else None
    return {
        "fitted_sd": fitted_sd,
        "sample_sd": sample_sd,
        "sd_ratio": fitted_sd / sample_sd if sample_sd > 0 else None,
        "ll_gamma": _clean_float(ll_gamma),
        "ll_norm": _clean_float(ll_norm) if ll_norm is not None else None,
        "ll_gap_norm": _clean_float(ll_gamma - ll_norm) if ll_norm is not None else None,
    }


def _analyze_scale(
    name: str,
    s_base: pd.Series,
    s_pert: pd.Series,
    scale: int,
    *,
    verify_spi: bool,
) -> list[dict[str, Any]]:
    """Measure one timescale's calendar-month fits and perturbation sensitivity for one series."""
    try:
        out_base, p_base = _fit_spei_gamma(s_base, scale, verify_spi=verify_spi)
    except Exception as exc:
        return [_error_row(name, scale, "base", exc)]
    try:
        out_pert, p_pert = _fit_spei_gamma(s_pert, scale)
    except Exception as exc:
        return [_error_row(name, scale, "pert", exc)]

    rows: list[dict[str, Any]] = []
    rolled = s_base.rolling(scale).sum().dropna()
    rolled_months = _series_months(rolled)
    s_direct: pd.Series | None = None
    direct_fit: tuple[pd.Series, dict[int, tuple[float, float, float]], np.ndarray] | None = None
    if scale > 1:
        s_direct = _direct_window_sums(s_base, scale)
        try:
            out_direct, p_direct = _fit_spei_gamma(s_direct, scale=1)
        except Exception as exc:
            rows.append(_error_row(name, scale, "direct", exc))
        else:
            direct_fit = (out_direct, p_direct, _series_months(out_direct))

    base_months = _series_months(out_base)
    for month in range(1, 13):
        shape, loc, sc = p_base[month]
        m_mask = base_months == month
        vb = out_base[m_mask].to_numpy()
        max_diff, changes_rel, non_fin_rel, mismatch_rel = _pair_diagnostics(vb, out_pert[m_mask].to_numpy())

        direct_diff: float | None = None
        shape_direct: float | None = None
        changes_dir = non_fin_dir = mismatch_dir = 0
        if direct_fit is not None:
            d_out, d_params, d_months = direct_fit
            shape_direct = d_params[month][0]
            direct_diff, changes_dir, non_fin_dir, mismatch_dir = _pair_diagnostics(
                vb, d_out[d_months == month].to_numpy()
            )

        x = rolled[rolled_months == month].to_numpy()
        max_accum_diff = (
            _accumulation_diff(x, s_direct[rolled_months == month].to_numpy()) if s_direct is not None else None
        )
        rows.append(
            {
                "unit": name,
                "scale": scale,
                "month": month,
                "n": len(x),
                "n_zeros": int((x == 0).sum()),
                "shape": shape,
                "loc": loc,
                "scale_param": sc,
                "shape_pert": p_pert[month][0],
                "shape_direct": shape_direct,
                **_fit_quality(x, shape, loc, sc),
                "max_diff_rel1e14": max_diff,
                "usdm_changes_rel1e14": changes_rel,
                "non_finite_rel1e14": non_fin_rel,
                "mask_mismatch_rel1e14": mismatch_rel,
                "max_diff_direct": direct_diff,
                "usdm_changes_direct": changes_dir,
                "non_finite_direct": non_fin_dir,
                "mask_mismatch_direct": mismatch_dir,
                "max_accum_diff_direct": max_accum_diff,
            }
        )
    return rows


def _analyze_unit(task: tuple[str, list[float], str, bool]) -> list[dict[str, Any]]:
    """Measure spei free-location gamma fits and perturbation sensitivity for one series."""
    name, values, start, verify_spi = task
    arr = np.asarray(values, dtype=np.float64)
    idx = pd.date_range(start, periods=len(arr), freq="MS")
    s_base = pd.Series(arr, index=idx, dtype=float)
    s_pert = pd.Series(perturb_relative(arr, name), index=idx, dtype=float)
    return [row for scale in SCALES for row in _analyze_scale(name, s_base, s_pert, scale, verify_spi=verify_spi)]


def _ll_stalled(x: np.ndarray, shape: float, loc: float, scale_param: float) -> bool:
    """Return whether the gamma fit's log-likelihood trails the normal MLE by more than ``LL_STALL_MARGIN``."""
    ll_gamma = scs.gamma.logpdf(x, shape, loc=loc, scale=scale_param).sum()
    ll_norm = scs.norm.logpdf(x, loc=float(x.mean()), scale=float(x.std())).sum()
    return bool(ll_gamma < ll_norm - LL_STALL_MARGIN)


def _check_inches_vs_mm(divisions: list[list[float]]) -> dict[str, Any]:
    """Compare native-inch vs millimetre (* 25.4) fits on a subset of Palmer divisions."""
    idx = pd.date_range("1895-01-01", periods=EXPECTED_PALMER_MONTHS, freq="MS")
    summary: dict[str, Any] = {
        str(scale): {
            "units": len(divisions),
            "fits": len(divisions) * 12,
            "shape_gt_50_in": 0,
            "shape_gt_50_mm": 0,
            "stalled_in": 0,
            "stalled_mm": 0,
            "max_abs_diff": 0.0,
            "fits_gt_5e-3": 0,
            "usdm_class_changes": 0,
        }
        for scale in SCALES
    }
    for values in divisions:
        arr = np.asarray(values, dtype=np.float64)
        s_in = pd.Series(arr, index=idx)
        s_mm = pd.Series(arr * 25.4, index=idx)
        for scale in SCALES:
            o_in, p_in = _fit_spei_gamma(s_in, scale)
            o_mm, p_mm = _fit_spei_gamma(s_mm, scale)
            r_in = s_in.rolling(scale).sum().dropna()
            r_mm = s_mm.rolling(scale).sum().dropna()
            in_months = _series_months(o_in)
            mm_months = _series_months(o_mm)
            rin_months = _series_months(r_in)
            rmm_months = _series_months(r_mm)
            bucket = summary[str(scale)]
            for month in range(1, 13):
                si, li, sci = p_in[month]
                sm, lm, scm = p_mm[month]
                bucket["shape_gt_50_in"] += int(si > SHAPE_RIDGE_THRESHOLD)
                bucket["shape_gt_50_mm"] += int(sm > SHAPE_RIDGE_THRESHOLD)
                bucket["stalled_in"] += int(_ll_stalled(r_in[rin_months == month].to_numpy(), si, li, sci))
                bucket["stalled_mm"] += int(_ll_stalled(r_mm[rmm_months == month].to_numpy(), sm, lm, scm))
                diff, changes, _, _ = _pair_diagnostics(
                    o_in[in_months == month].to_numpy(), o_mm[mm_months == month].to_numpy()
                )
                if diff is not None:
                    bucket["max_abs_diff"] = max(bucket["max_abs_diff"], diff)
                    bucket["fits_gt_5e-3"] += int(diff > 5e-3)
                    bucket["usdm_class_changes"] += changes
    return summary


def _worker_main() -> None:
    """Entry point executed inside the locked intercomparison/adapters/vonk_spei environment."""
    payload = json.load(sys.stdin)
    frame = pd.read_csv(io.StringIO(payload["debilt_csv_text"]), index_col=0, parse_dates=True)
    monthly = frame[DEBILT_COLUMN].multiply(1e3).resample("ME").sum()
    debilt_start = f"{monthly.index[0]:%Y-%m}-01"
    debilt_span = f"{monthly.index[0]:%Y-%m} to {monthly.index[-1]:%Y-%m}"
    debilt_rows = _analyze_unit(("debilt", [float(v) for v in monthly.to_numpy()], debilt_start, True))

    divisions = sorted(payload["palmer_precip"].items())
    tasks = [(name, values, "1895-01-01", idx == 0) for idx, (name, values) in enumerate(divisions)]
    workers = min(os.cpu_count() or 4, 8)
    palmer_rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(_analyze_unit, tasks, chunksize=8):
            palmer_rows.extend(result)

    stride = int(payload["unit_check_stride"])
    unit_check = _check_inches_vs_mm([values for _, values in divisions[::stride]])
    report = {
        "software": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "spei": version("spei"),
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "scipy": version("scipy"),
        },
        "debilt_months": len(monthly),
        "debilt_span": debilt_span,
        "debilt_rows": debilt_rows,
        "palmer_rows": palmer_rows,
        "unit_check_inches_vs_mm": unit_check,
    }
    print("RESULT " + json.dumps(report, allow_nan=False))


def run_in_vonk_env(payload: dict[str, Any]) -> dict[str, Any]:
    """Run this script's worker inside the locked vonk_spei adapter environment."""
    if os.name != "posix":
        raise SystemExit("the conditioning study requires POSIX process-group support")
    command = [
        "uv",
        "run",
        "--locked",
        "--project",
        str(VONK_SPEI_PROJECT),
        "python",
        "-I",
        str(Path(__file__).resolve()),
        "--worker",
    ]
    data = json.dumps(payload, allow_nan=False).encode("utf-8")
    try:
        # own session so a timeout can kill uv, the worker, and its process pool together
        process = subprocess.Popen(  # nosec B603
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except FileNotFoundError as error:
        raise SystemExit(f"could not start uv: {error}") from error
    with process:
        try:
            stdout, stderr = process.communicate(data, timeout=600)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            # The detached group can exit before it receives the signal.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            if isinstance(error, subprocess.TimeoutExpired):
                raise SystemExit(f"vonk_spei worker exceeded {error.timeout} seconds") from error
            raise
    if process.returncode != 0:
        raise SystemExit(f"vonk_spei worker failed: {stderr[-2000:].decode(errors='replace')}")
    for line in reversed(stdout.splitlines()):
        if line.startswith(b"RESULT "):
            try:
                return cast(dict[str, Any], json.loads(line.removeprefix(b"RESULT ")))
            except json.JSONDecodeError as error:
                raise SystemExit("vonk_spei worker returned invalid JSON") from error
    raise SystemExit(f"vonk_spei worker emitted no RESULT line: {stdout[-500:]!r} {stderr[-1500:]!r}")


def main(debilt_bytes: bytes) -> dict[str, Any]:
    """Verify inputs, run the locked spei worker, and assemble the summary report."""
    digest = hashlib.sha256(debilt_bytes).hexdigest()
    if digest != DEBILT_SHA256:
        raise SystemExit(f"stdin: sha256 {digest} is not the pinned input {DEBILT_SHA256}")

    div_dirs = sorted(p for p in PALMER_DIR.iterdir() if p.is_dir() and (p / PRECIP_FILE).exists())
    if len(div_dirs) != EXPECTED_PALMER_DIVISIONS:
        raise SystemExit(
            f"expected {EXPECTED_PALMER_DIVISIONS} Palmer divisions in {PALMER_DIR}, found {len(div_dirs)}"
        )
    precip_files: dict[Path, bytes] = {}
    palmer_precip: dict[str, list[float]] = {}
    for div in div_dirs:
        path = div / PRECIP_FILE
        data = precip_files[path] = path.read_bytes()
        arr = np.load(io.BytesIO(data))
        if arr.shape != (EXPECTED_PALMER_MONTHS,):
            raise SystemExit(f"{div.name}: expected ({EXPECTED_PALMER_MONTHS},), found {arr.shape}")
        palmer_precip[div.name] = arr.astype(np.float64).tolist()

    recorded_t1 = json.loads(T1_CHECKSUMS.read_text(encoding="utf-8"))["precip"]
    palmer_digest = subset_digest(precip_files, root=ROOT)
    if palmer_digest != recorded_t1["sha256"]:
        raise SystemExit(f"T1/precip: sha256 {palmer_digest} does not match {T1_CHECKSUMS} ({recorded_t1['sha256']})")

    payload = {
        "debilt_csv_text": debilt_bytes.decode("utf-8"),
        "palmer_precip": palmer_precip,
        "unit_check_stride": UNIT_CHECK_STRIDE,
    }
    raw = run_in_vonk_env(payload)
    debilt_rows = raw["debilt_rows"]
    palmer_rows = raw["palmer_rows"]
    for rows in (debilt_rows, palmer_rows):
        for row in rows:
            if "error" in row:
                raise SystemExit(f"fit failed for {row['unit']} at SPI-{row['scale']}: {row['error']}")

    return {
        "inputs": {
            "debilt_sha256": digest,
            "debilt_months": raw["debilt_months"],
            "debilt_span": raw["debilt_span"],
            "palmer_divisions": len(div_dirs),
            "palmer_months_per_division": EXPECTED_PALMER_MONTHS,
            "palmer_precip_sha256": palmer_digest,
            "scales": list(SCALES),
            "rel_eps": REL_EPS,
            "seed": SEED,
        },
        "software": raw["software"],
        "debilt": {
            "summary": summarize_dataset(debilt_rows, n_units=1),
            "fits": debilt_rows,
        },
        "palmer": {
            "summary": summarize_dataset(palmer_rows, n_units=len(div_dirs)),
            "unit_check_inches_vs_mm": raw["unit_check_inches_vs_mm"],
        },
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        _worker_main()
    elif len(sys.argv) != 1 or sys.stdin.isatty():
        raise SystemExit(__doc__)
    else:
        print(json.dumps(main(sys.stdin.buffer.read()), indent=2, allow_nan=False))
