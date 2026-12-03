"""Isolate the De Bilt SPI-3 disagreement between spei and standard_precip (#1733).

``agreement`` compares the notebook calls and separates the xclim fit on the
same sums as spei, the xclim aggregation change, and the xclim location switch.
``fits`` records the free-location parameters and likelihoods on those sums.
``software`` records the numerical dependencies of each comparator.

The notebook's data is not committed. Run with the pinned input on stdin:

``uv run --locked python scripts/isolate_debilt_spi_fit_path.py < DEBILT.csv``

The first run needs network access to build the comparator environments.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess  # nosec B404 # Only uv runs, with module-built arguments and no shell.
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import scipy.stats

DATA_SHA256 = "d6aba6e088e917f1e371eeb807cdc16438af5f6c20f41c38034c05af1d2fa9ff"
COLUMN = "Prec [m/d] 260_DEBILT"
SCALE = 3
NUMERICAL_PINS = ["numpy==2.4.6", "pandas==3.1.1", "scipy==1.17.1"]
# Freezes the comparators' other transitive dependencies.
EXCLUDE_NEWER = "2026-12-03T00:00:00Z"
ROOT = Path(__file__).resolve().parents[1]
XCLIM_PROJECT = ROOT / "intercomparison" / "adapters" / "xclim"

_PREAMBLE = """
import json
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
times, precipitation = json.load(sys.stdin)
monthly = pd.Series(precipitation, index=pd.DatetimeIndex(times), dtype=float)
scale = int(sys.argv[1])

def report(package, times, values, **details):
    print("RESULT " + json.dumps({
        "version": version(package),
        "software": {"python": sys.version.split()[0], **{
            name: version(name) for name in ("numpy", "pandas", "scipy")
        }},
        "scores": {t: float(v) for t, v in zip(times, values, strict=True) if np.isfinite(v)},
        **details,
    }, allow_nan=False))
"""

_XCLIM_CALL = """
from unittest.mock import patch

sys.path.insert(0, sys.argv[2])
import adapter
from xclim.compute import stats

location, aggregation = sys.argv[3:5]
if aggregation == "sum":
    # Give xclim the exact accumulated values used by spei, without rolling again.
    monthly = monthly.rolling(scale).sum()
    scale = 1
labels = monthly.index.strftime("%Y-%m").tolist()
positions = {
    "scale": scale,
    "distribution": "gamma",
    "estimator": "ml",
    "location_offset": location,
    "zero_handling": "mass_n0_over_n",
    "calibration_period": f"{monthly.index[0]:%Y}/{monthly.index[-1]:%Y}",
}
request = {"index": "spi", "inputs": {"precip": {"units": "mm"}}, "positions": positions}
parameters = {}
fit_parameters = stats.standardized_index_fit_params

def capture_parameters(*args, **kwargs):
    fitted = fit_parameters(*args, **kwargs)
    parameters.update(zip(fitted["month"].astype(str).values.tolist(), fitted.values.tolist(), strict=True))
    return fitted

# Record the parameters the adapter uses, without fitting a second time.
with patch.object(stats, "standardized_index_fit_params", side_effect=capture_parameters):
    result = adapter.compute(request, {"precip": (labels, monthly.tolist())})
times, values = result["series"]["spi"]
method = result["effective_method"]
if not parameters or method["location_offset"] != location or method["calibration_period"] != f"{labels[0]}/{labels[-1]}":
    raise ValueError(f"Unexpected xclim fit or method: {method}")
report("xclim", times, values, parameters=parameters, method=method, warnings=result["warnings"])
"""

_SPEI_CALL = """
import scipy.stats as scs
import spei
from spei.si import SI

options = {"dist": scs.gamma, "prob_zero": True, "timescale": scale, "fit_freq": "ME"}
out = spei.spi(monthly, **options)
fit = SI(monthly, **options, fit_window=0, fit_method="MLE", normal_scores_transform=False, agg_func="sum")
fit.fit_distribution()
if not fit.norm_ppf().equals(out):
    raise ValueError("spei SI scores differ from the notebook call")
parameters = {}
for month, values in out.groupby(out.index.month):
    dist = fit.get_dist(values.index[0])
    parameters[str(month)] = [float(v) for v in (*dist.pars, dist.loc, dist.scale)]
report("spei", out.index.strftime("%Y-%m"), out.to_numpy(), parameters=parameters)
"""

_STANDARD_PRECIP_CALL = """
from standard_precip.spi import SPI
labels = monthly.index.strftime("%Y-%m").tolist()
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
report("standard-precip", scored["date"].dt.strftime("%Y-%m"), scored[f"x_scale_{scale}_calculated_index"])
"""


def run_in_pin(prelude: list[str], label: str, code: str, data: bytes, *extra: str) -> dict[str, Any]:
    """Run the comparator with the normalized data on stdin, and read its JSON."""
    command = [*prelude, "python", "-I", "-c", _PREAMBLE + code, str(SCALE), *extra]
    try:
        # The command is built from module constants and fixed arguments; the data goes on stdin.
        completed = subprocess.run(command, input=data, check=True, capture_output=True, timeout=300)  # nosec B603
    except subprocess.CalledProcessError as error:
        raise SystemExit(
            f"{label}: the child process failed: {error.stderr[-2000:].decode(errors='replace')}"
        ) from error
    except subprocess.TimeoutExpired as error:
        raise SystemExit(f"{label}: the child process exceeded {error.timeout} seconds") from error
    except FileNotFoundError as error:
        raise SystemExit(f"{label}: could not start uv: {error}") from error
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(b"RESULT "):
            try:
                return cast(dict[str, Any], json.loads(line.removeprefix(b"RESULT ")))
            except json.JSONDecodeError as error:
                raise SystemExit(f"{label}: invalid JSON report") from error
    raise SystemExit(
        f"{label}: no JSON from the child process: {completed.stdout[-500:]!r} {completed.stderr[-1500:]!r}"
    )


def agreement(one: dict[str, float], other: dict[str, float]) -> dict[str, Any]:
    """Compare scores on the same complete set of months."""
    if not one or one.keys() != other.keys():
        raise ValueError("comparators must score the same nonempty set of months")
    times = sorted(one)
    a = np.array([one[t] for t in times])
    b = np.array([other[t] for t in times])
    difference = np.abs(a - b)
    worst = int(np.argmax(difference))
    calendar = np.array([int(t[5:7]) for t in times])
    return {
        "months": len(times),
        "max": float(difference[worst]),
        "worst_month": times[worst],
        "worst_month_values": [float(a[worst]), float(b[worst])],
        "mean_absolute": round(float(difference.mean()), 4),
        "rmse": round(float(np.sqrt((difference**2).mean())), 4),
        "pearson_r": round(float(np.corrcoef(a, b)[0, 1]), 4),
        "share_above_0.5": round(float((difference > 0.5).mean()), 4),
        "mean_absolute_by_calendar_month": {
            int(m): round(float(difference[calendar == m].mean()), 2) for m in sorted(set(calendar.tolist()))
        },
    }


def _throwaway(pin: str) -> list[str]:
    """Build an isolated environment with the comparator and numerical pins."""
    command = ["uv", "run", "--isolated", "--no-project", "--python", "3.14", "--exclude-newer", EXCLUDE_NEWER]
    for requirement in (pin, *NUMERICAL_PINS):
        command.extend(["--with", requirement])
    return command


def main(data: bytes) -> dict[str, Any]:
    """Run the study on the hash-verified notebook data."""
    digest = hashlib.sha256(data).hexdigest()
    if digest != DATA_SHA256:
        raise SystemExit(f"stdin: sha256 {digest} is not the pinned input {DATA_SHA256}")
    frame = pd.read_csv(io.BytesIO(data), index_col=0, parse_dates=True)
    monthly = frame[COLUMN].multiply(1e3).resample("ME").sum()
    payload = json.dumps([monthly.index.strftime("%Y-%m-%d").tolist(), monthly.tolist()], allow_nan=False).encode()
    spei = run_in_pin(_throwaway("spei==0.8.3"), "spei", _SPEI_CALL, payload)
    standard = run_in_pin(_throwaway("standard-precip==2.0.0"), "standard_precip", _STANDARD_PRECIP_CALL, payload)
    xclim = ["uv", "run", "--locked", "--project", str(XCLIM_PROJECT)]
    xclim_sums = run_in_pin(xclim, "xclim fitted sums", _XCLIM_CALL, payload, str(XCLIM_PROJECT), "fitted", "sum")
    xclim_means = run_in_pin(xclim, "xclim fitted means", _XCLIM_CALL, payload, str(XCLIM_PROJECT), "fitted", "mean")
    xclim_fixed = run_in_pin(xclim, "xclim fixed means", _XCLIM_CALL, payload, str(XCLIM_PROJECT), "fixed_0", "mean")

    sums = monthly.rolling(SCALE).sum().dropna()
    expected = set(sums.index.strftime("%Y-%m"))
    runs = {
        "spei": spei,
        "standard_precip": standard,
        "xclim_fitted_sums": xclim_sums,
        "xclim_fitted_means": xclim_means,
        "xclim_fixed_at_zero": xclim_fixed,
    }
    for name, run in runs.items():
        if run["scores"].keys() != expected:
            raise SystemExit(f"{name}: scores do not cover all {len(expected)} complete windows")

    fits = {}
    for month, group in sums.groupby(sums.index.month):
        key = str(month)
        x = group.to_numpy()
        row = {"values": len(x), "sample_sd": round(float(x.std(ddof=1)), 3)}
        likelihoods = []
        for name, run in (("spei", spei), ("xclim", xclim_sums)):
            shape, loc, scale = run["parameters"][key]
            ll = float(scipy.stats.gamma.logpdf(x, shape, loc, scale).sum())
            likelihoods.append(ll)
            row.update(
                {
                    f"{name}_shape": round(shape, 3),
                    f"{name}_location": round(loc, 3),
                    f"{name}_scale": round(scale, 3),
                    f"{name}_fitted_sd": round(float(np.sqrt(shape) * scale), 3),
                    f"{name}_log_likelihood": round(ll, 3),
                }
            )
        row["log_likelihood_gap"] = round(likelihoods[1] - likelihoods[0], 3)
        fits[key] = row

    return {
        "input_sha256": digest,
        "months": {"monthly": len(monthly), "three_month_sums": len(sums)},
        "zero_months": {
            "monthly_zeros": monthly.index[np.equal(monthly.to_numpy(), 0)].strftime("%Y-%m").tolist(),
            "zero_sum_windows": int(np.count_nonzero(np.equal(sums.to_numpy(), 0))),
            "minimum_sum": round(float(sums.min()), 1),
            "minimum_sum_month": sums.idxmin().strftime("%Y-%m"),
        },
        "agreement": {
            "spei_vs_standard_precip": agreement(spei["scores"], standard["scores"]),
            "spei_vs_xclim_fitted_sums": agreement(spei["scores"], xclim_sums["scores"]),
            "xclim_fitted_sums_vs_means": agreement(xclim_sums["scores"], xclim_means["scores"]),
            "xclim_fitted_means_vs_xclim_fixed_at_zero": agreement(xclim_means["scores"], xclim_fixed["scores"]),
            "standard_precip_vs_xclim_fixed_at_zero": agreement(standard["scores"], xclim_fixed["scores"]),
        },
        "software": {name: {"comparator": run["version"], **run["software"]} for name, run in runs.items()},
        "xclim_calls": {
            name: {"method": run["method"], "warnings": run["warnings"]}
            for name, run in runs.items()
            if name.startswith("xclim_")
        },
        "fits": fits,
    }


if __name__ == "__main__":
    if len(sys.argv) != 1 or sys.stdin.isatty():
        raise SystemExit(__doc__)
    print(json.dumps(main(sys.stdin.buffer.read()), indent=2, allow_nan=False))
