"""Isolate the De Bilt SPI-3 disagreement between spei and standard_precip (#1733, REFIMPL-14 follow-up).

spei's example notebook compares its SPI-3 of monthly De Bilt precipitation against standard_precip's and
concludes that the difference is "very small". The two differ by up to 2.09 SPI units. This script runs the three
packages that implement the comparison, each in its own pinned environment, and then says which documented
position explains how much of the gap.

``agreement`` holds six pairwise comparisons over the months both sides report:

- ``spei_vs_standard_precip``: the notebook's two calls, which is the gap to explain.
- ``spei_vs_xclim_fitted``: the same free-location maximum-likelihood fit in two packages, so the fit path.
- ``xclim_fitted_vs_xclim_fixed_at_zero``: one package, the location offset switched, so the location offset.
- ``standard_precip_vs_xclim_fixed_at_zero``: an identity, which lets the row above be read as the location offset.
- ``profile_fit_vs_xclim_fitted``: a cross-check with a residual, from a location-profile fit this script computes.
- ``spei_emulation_vs_spei``: a second identity, that the fit this script attributes to spei is spei's own.

``fits`` holds, per calendar month, the parameters and log-likelihood of spei's fit and of xclim's, the gap between
them, each fitted standard deviation and the sample standard deviation. ``zero_months`` records whether the zero
position can act on this input at all, and ``versions`` the package versions the children reported.

The notebook's data is not committed. Run with the pinned input:

``uv run python scripts/isolate_debilt_spi_fit_path.py <DEBILT.csv>``

The first run needs network access: two throwaway environments are built from the pins in ``PINS``, and the
adapter environment of ``intercomparison/adapters/xclim`` is built from its ``uv.lock``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import scipy.special
import scipy.stats

DATA_SHA256 = "d6aba6e088e917f1e371eeb807cdc16438af5f6c20f41c38034c05af1d2fa9ff"
COLUMN = "Prec [m/d] 260_DEBILT"
SCALE = 3
PINS = {"spei": "spei==0.8.3", "standard_precip": "standard-precip==2.0.0"}
ROOT = Path(__file__).resolve().parents[1]
XCLIM_PROJECT = ROOT / "intercomparison" / "adapters" / "xclim"

_PREAMBLE = """
import json
import sys
import numpy as np, pandas as pd
path, column, scale = sys.argv[1], sys.argv[2], int(sys.argv[3])
frame = pd.read_csv(path, index_col=0, parse_dates=True)
monthly = frame[column].multiply(1e3).resample("ME").sum()
"""

_XCLIM_CALL = """
sys.path.insert(0, sys.argv[4])
sys.path.insert(0, sys.argv[5])
import adapter
positions = {
    "scale": scale,
    "distribution": "gamma",
    "estimator": "ml",
    "location_offset": sys.argv[6],
    "zero_handling": "mass_n0_over_n",
    "calibration_period": f"{monthly.index[0]:%Y}/{monthly.index[-1]:%Y}",
}
request = {"index": "spi", "inputs": {"precip": {"units": "mm"}}, "positions": positions}
labels = [f"{t:%Y-%m}" for t in monthly.index]
result = adapter.compute(request, {"precip": (labels, [float(v) for v in monthly.to_numpy()])})
times, values = result["series"]["spi"]
from xclim.compute.stats import standardized_index_fit_params
import xarray as xr
axis = xr.DataArray(
    monthly.to_numpy(),
    dims="time",
    coords={"time": pd.date_range(f"{monthly.index[0]:%Y-%m}-01", periods=len(monthly), freq="MS")},
    attrs={"units": "mm/d"},
)
# the same fit the adapter made, on the rolling means, exposed as parameters
fitted = standardized_index_fit_params(axis, freq="MS", window=scale, dist="gamma", method="ML", zero_inflated=True)
parameters = {str(int(m)): [float(v) for v in row] for m, row in zip(fitted["month"].values, fitted.values)}
print(json.dumps({
    "version": __import__("xclim").__version__,
    "times": list(times),
    "values": [float(v) for v in values],
    "parameters": parameters,
}))
"""

_SPEI_CALL = """
import scipy.stats as scs, spei as si
import spei
out = si.spi(monthly, dist=scs.gamma, prob_zero=True, timescale=scale, fit_freq="ME")
print(json.dumps({
    "version": spei.__version__,
    "times": [f"{t:%Y-%m}" for t in out.index],
    "values": [float(v) for v in out.to_numpy()],
}))
"""

_STANDARD_PRECIP_CALL = """
from standard_precip.spi import SPI
labels = [f"{t:%Y-%m}" for t in monthly.index]
dates = pd.date_range(f"{labels[0]}-01", periods=len(labels), freq="MS")
scored = SPI().calculate(
    pd.DataFrame({"date": dates, "x": monthly.to_numpy()}),
    "date",
    "x",
    scale=scale,
    dist_type="gam",
    fit_type="mle",
    freq="M",
)
import importlib.metadata
print(json.dumps({
    "version": importlib.metadata.version("standard-precip"),
    "times": labels,
    "values": [float(v) for v in scored.iloc[:, -1].to_numpy()],
}))
"""


def run_in_pin(prelude: list[str], label: str, code: str, data: Path, extra: list[str]) -> dict[str, Any]:
    """Run ``code`` in the environment ``prelude`` selects, and read its JSON."""
    command = [*prelude, "python", "-c", _PREAMBLE + code, str(data), COLUMN, str(SCALE), *extra]
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"{label}: the child process failed: {error.stderr[-2000:]}") from error
    # a child may print diagnostics to stdout (xclim's numba warnings do), so read the last JSON line
    for line in reversed(completed.stdout.splitlines()):
        if not line.startswith("{"):
            continue
        try:
            return cast(dict[str, Any], json.loads(line))
        except json.JSONDecodeError:
            continue
    raise SystemExit(f"{label}: no JSON from the child process: {completed.stdout[-500:]} {completed.stderr[-1500:]}")


def monthly_sums(data: Path) -> pd.Series:
    """The notebook's cells 3 and 4: metres per day to millimetres, then monthly totals."""
    frame = pd.read_csv(data, index_col=0, parse_dates=True)
    return frame[COLUMN].multiply(1e3).resample("ME").sum()


def _conditional(x: np.ndarray, loc: float) -> tuple[float, float, float, float]:
    """The gamma fit with ``loc`` imposed: shape from the closed form, scale from the mean, and its log-likelihood."""
    y = x - loc
    target = float(np.log(y.mean()) - np.log(y).mean())
    # log(shape) - digamma(shape) falls from infinity to zero as the shape grows
    low, high = 1e-12, 1e16
    for _ in range(120):
        middle = np.sqrt(low * high)
        if np.log(middle) - scipy.special.digamma(middle) > target:
            low = middle
        else:
            high = middle
    shape = np.sqrt(low * high)
    scale = float(y.mean()) / shape
    return float(shape), loc, scale, float(scipy.stats.gamma.logpdf(x, shape, loc, scale).sum())


def profile_fit(x: np.ndarray) -> tuple[float, float, float]:
    """The gamma fit with a free location, found by profiling the location on a bounded range.

    Conditional on the location the fit is closed form, so a coarse profile over legal locations and bisection on
    its bracket need no starting values. This is a package-neutral reference: scipy's own ``gamma.fit`` starts from
    guesses, and on these groups the guess decides which point it stops at.

    The range is bounded at ``min - 50 sd``, and the model's likelihood has no maximum to find: it is unbounded as
    the location approaches the smallest value with a shape below 1, and along the other direction it tends to a
    normal likelihood. The fit returned here is the best point on that bounded range, no more.
    """
    floor = float(x.min() - 50 * x.std())
    best = _conditional(x, floor)
    for loc in np.linspace(floor, float(np.nextafter(x.min(), -np.inf)), 501):
        candidate = _conditional(x, float(loc))
        if candidate[3] > best[3]:
            best = candidate
    low, high = max(best[1] - 2 * x.std(), floor), min(best[1] + 2 * x.std(), float(np.nextafter(x.min(), -np.inf)))
    for _ in range(60):
        quarters = np.linspace(low, high, 5)
        left, right = _conditional(x, float(quarters[2])), _conditional(x, float(quarters[3]))
        if left[3] >= right[3]:
            high = float(quarters[3])
        else:
            low = float(quarters[2])
    return _conditional(x, (low + high) / 2)[:3]


def series(frame: pd.DataFrame, fit: Callable[[np.ndarray], tuple[float, float, float]]) -> dict[str, float]:
    """SPI of each calendar-month group under ``fit``, with the zero mass n0 / n on the CDF, as both packages do."""
    scored: dict[str, float] = {}
    for month in sorted(frame["month"].unique().tolist()):
        group = frame.loc[frame["month"] == month, "value"]
        x = group.to_numpy()
        p0 = float(np.count_nonzero(x == 0.0)) / len(x)
        cdf = np.clip(p0 + (1 - p0) * scipy.stats.gamma.cdf(x, *fit(x)), 1e-16, 1 - 1e-16)
        cdf[x == 0.0] = p0
        scored.update(zip((f"{t:%Y-%m}" for t in group.index), scipy.stats.norm.ppf(cdf), strict=True))
    return scored


def agreement(one: dict[str, float], other: dict[str, float]) -> dict[str, Any]:
    times = sorted(set(one) & set(other))
    a = np.array([one[t] for t in times])
    b = np.array([other[t] for t in times])
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    times = [t for t, kept in zip(times, keep, strict=True) if kept]
    difference = np.abs(a - b)
    worst = int(np.argmax(difference))
    calendar = np.array([int(t[5:7]) for t in times])
    return {
        "months": len(times),
        "max": round(float(difference.max()), 4),
        "worst_month": times[worst],
        "mean_absolute": round(float(difference.mean()), 4),
        "rmse": round(float(np.sqrt((difference**2).mean())), 4),
        "pearson_r": round(float(np.corrcoef(a, b)[0, 1]), 4),
        "share_above_0.5": round(float((difference > 0.5).mean()), 4),
        "mean_absolute_by_calendar_month": {
            int(m): round(float(difference[calendar == m].mean()), 2) for m in sorted(set(calendar.tolist()))
        },
    }


def _throwaway(pin: str) -> list[str]:
    """A ``uv`` prelude that builds an environment holding one pinned comparator only."""
    return ["uv", "run", "--no-project", "--with", pin]


def _xclim() -> list[str]:
    """A ``uv`` prelude for the adapter environment of ``intercomparison/adapters/xclim``."""
    return ["uv", "run", "--locked", "--project", str(XCLIM_PROJECT)]


def main(data: Path) -> dict[str, Any]:
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        raise SystemExit(f"{data}: sha256 {digest} is not the pinned input {DATA_SHA256}")
    spei = run_in_pin(_throwaway(PINS["spei"]), "spei", _SPEI_CALL, data, [])
    standard_precip = run_in_pin(
        _throwaway(PINS["standard_precip"]), "standard_precip", _STANDARD_PRECIP_CALL, data, []
    )
    xclim_paths = [str(ROOT / "intercomparison"), str(XCLIM_PROJECT)]
    xclim_fitted = run_in_pin(_xclim(), "xclim fitted", _XCLIM_CALL, data, [*xclim_paths, "fitted"])
    xclim_fixed = run_in_pin(_xclim(), "xclim fixed_0", _XCLIM_CALL, data, [*xclim_paths, "fixed_0"])
    spei_series = dict(zip(spei["times"], spei["values"], strict=True))
    sp_series = dict(zip(standard_precip["times"], standard_precip["values"], strict=True))
    fitted_series = dict(zip(xclim_fitted["times"], xclim_fitted["values"], strict=True))
    fixed_series = dict(zip(xclim_fixed["times"], xclim_fixed["values"], strict=True))

    monthly = monthly_sums(data)
    sums = monthly.rolling(SCALE, min_periods=SCALE).sum().dropna()
    frame = pd.DataFrame(
        {"value": sums.to_numpy(), "month": np.asarray(pd.DatetimeIndex(sums.index).month)}, index=sums.index
    )

    fits: dict[str, Any] = {}
    for month in sorted(frame["month"].unique().tolist()):
        x = frame.loc[frame["month"] == month, "value"].to_numpy()
        used = scipy.stats.gamma.fit(x, scale=x.std(), method="MLE")
        # xclim fitted the rolling means, so its location and scale come back a factor of SCALE too small
        theirs = xclim_fitted["parameters"][str(month)]
        compared = (theirs[0], theirs[1] * SCALE, theirs[2] * SCALE)
        ours = float(scipy.stats.gamma.logpdf(x, *used).sum())
        theirs_ll = float(scipy.stats.gamma.logpdf(x, *compared).sum())
        fits[str(month)] = {
            "values": len(x),
            "sample_sd": round(float(x.std(ddof=1)), 3),
            "spei_shape": round(float(used[0]), 3),
            "spei_location": round(float(used[1]), 3),
            "spei_scale": round(float(used[2]), 3),
            "spei_fitted_sd": round(float(np.sqrt(used[0]) * used[2]), 3),
            "spei_log_likelihood": round(ours, 3),
            "xclim_shape": round(compared[0], 3),
            "xclim_location": round(compared[1], 3),
            "xclim_scale": round(compared[2], 3),
            "xclim_fitted_sd": round(float(np.sqrt(compared[0]) * compared[2]), 3),
            "xclim_log_likelihood": round(theirs_ll, 3),
            "log_likelihood_gap": round(theirs_ll - ours, 3),
        }

    profiled = series(frame, profile_fit)
    emulated = series(frame, lambda x: scipy.stats.gamma.fit(x, scale=x.std(), method="MLE"))
    return {
        "input_sha256": digest,
        "months": {"monthly": len(monthly), "three_month_sums": len(frame)},
        "zero_months": {
            "monthly_zeros": int(np.count_nonzero(monthly.to_numpy() == 0.0)),
            "zero_sum_windows": int(np.count_nonzero(sums.to_numpy() == 0.0)),
            "minimum_sum": round(float(np.min(sums.to_numpy())), 1),
        },
        "agreement": {
            "spei_vs_standard_precip": agreement(spei_series, sp_series),
            "spei_vs_xclim_fitted": agreement(spei_series, fitted_series),
            "xclim_fitted_vs_xclim_fixed_at_zero": agreement(fitted_series, fixed_series),
            "profile_fit_vs_xclim_fitted": agreement(profiled, fitted_series),
            "standard_precip_vs_xclim_fixed_at_zero": agreement(sp_series, fixed_series),
            "spei_emulation_vs_spei": agreement(emulated, spei_series),
        },
        "versions": {
            "spei": spei["version"],
            "standard_precip": standard_precip["version"],
            "xclim": xclim_fitted["version"],
        },
        "fits": fits,
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(json.dumps(main(Path(sys.argv[1])), indent=2))
