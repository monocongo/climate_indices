"""Run ktripa/scpdsi-tools scpdsi() on the 344 fixture divisions and summarize against the Wells oracle.

usage: run_all.py <upstream-checkout> <repo> <outdir>

Inputs are the committed monthly precipitation and PET (inches), per-division AWC (inches), and the
1931-1990 calibration window, so the run is like-for-like with tests/fixture/palmer/<div>/sc*.npy.
Writes (divisions, 1536) text matrices and, for REFIMPL-31, stages.npz with the water balance,
departures, K', unscaled Z, duration factors and outputs. The printout only reproduces the smoke
numbers quoted in palmer-comparators.md. PALMER_DIVISIONS (comma-separated ids) limits the run.
alpha to delta and T are not returned by the upstream functions, so stages.npz does not include them.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # python -I adds neither the script dir nor cwd
from _safe_path import path_arg as _path  # type: ignore[import-not-found]  # noqa: E402

sys.path.insert(0, str(_path(sys.argv[1])))  # -I mode does not add the script or cwd to sys.path
import scpdsi_tools  # type: ignore[import-not-found]  # noqa: E402

repo, out = _path(sys.argv[2]), _path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
divs = json.load(open(repo / "tests/fixture/nclimdiv/divisions.json"))
awc = json.load(open(repo / "tests/fixture/palmer_awc.json"))
fx = repo / "tests/fixture/palmer"
if wanted := os.environ.get("PALMER_DIVISIONS"):
    keep = {item.strip() for item in wanted.split(",")}
    divs = [d for d in divs if d in keep]
poy = scpdsi_tools.period_of_year(pd.date_range("1895-01-01", periods=1536, freq="MS"), "monthly")
BALANCE = {"pr": "pr", "pro": "pro", "pl": "pl", "r": "r", "tl": "l", "et": "et", "ro": "ro"}
stages: dict[str, list[np.ndarray]] = {}
dates = pd.date_range("1895-01-01", periods=1536, freq="MS")
cols = {"pdsi": "scpdsi", "zindex": "sczindex", "phdi": "scphdi", "pmdi": "scpmdi"}
got: dict[str, list[np.ndarray]] = {c: [] for c in cols}
for d in divs:
    p = np.load(fx / d / "precips.npy").astype(float)
    e = np.load(fx / d / "pet.npy").astype(float)
    r = scpdsi_tools.scpdsi(
        p, e, dates, awc[d], "monthly", calibration_start="1931-01-01", calibration_end="1990-12-31", units="inch"
    )
    for c in cols:
        got[c].append(r[c].to_numpy())
    # the steps scpdsi() takes before its rescaling, with the same private functions and defaults
    calibration = (dates >= pd.Timestamp("1931-01-01")) & (dates <= pd.Timestamp("1990-12-31"))
    balance = scpdsi_tools._water_balance(p, e, float(awc[d]))
    departure, k_prime = scpdsi_tools._cafec(balance, p, e, poy, 12, calibration)
    z = k_prime[poy - 1] * departure
    p_q = (scpdsi_tools.PALMER_P, scpdsi_tools.PALMER_Q)
    default = ((1.0 - p_q[0]) / p_q[1], p_q[0] / p_q[1])
    wet = scpdsi_tools._duration_factors(z[calibration], +1, 48) or default
    dry = scpdsi_tools._duration_factors(z[calibration], -1, 48) or default
    row = {stage: balance[key] for stage, key in BALANCE.items()}
    row.update(d=departure, kprime=k_prime, k=k_prime, z=z, dur=np.array([*wet, *dry]))
    row.update(z_final=r["zindex"].to_numpy(), pdsi=r["pdsi"].to_numpy())
    row.update(phdi=r["phdi"].to_numpy(), pmdi=r["pmdi"].to_numpy())
    for stage, values in row.items():
        stages.setdefault(stage, []).append(values)
np.savez_compressed(out / "stages.npz", **{stage: np.stack(values) for stage, values in stages.items()})
(out / "divisions.json").write_text(json.dumps({"divisions": divs}) + "\n")
for c in cols:
    np.savetxt(out / f"{c}.txt", np.stack(got[c]), fmt="%.17g")

for c, ref in cols.items():
    a = np.stack(got[c])
    oracle = np.stack([np.load(fx / d / f"{ref}.npy").astype(float) for d in divs])
    d = np.abs(a - oracle)
    print(
        f"{ref:9s} finite {int(np.isfinite(a).sum())} of {a.size}; median of per-division medians "
        f"{np.nanmedian(np.nanmedian(d, 1)):.4f}, within 5e-5 {np.nanmean(d <= 5e-5):.3f}, "
        f"within 0.05 {np.nanmean(d <= 0.05):.3f}, months > 1: {int(np.nansum(d > 1))}"
    )
