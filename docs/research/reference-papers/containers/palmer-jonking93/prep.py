"""Write JonKing93/pdsi inputs for the 344 fixture divisions as plain-text matrices.

usage: prep.py <repo> <outdir>

precip_in.txt, pet_in.txt: (344, 1536) inches, row order = divisions.json.
awc.txt: (344, 1) total available water capacity, inches (tests/fixture/palmer_awc.json).
temp_c_0101.txt: (1536, 1) degrees C for division 0101, for the as-published run only.
PALMER_DIVISIONS (comma-separated ids) limits the matrix rows; the row order is written to
<outdir>/divisions.json.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # python -I adds neither the script dir nor cwd
from _safe_path import path_arg as _path  # type: ignore[import-not-found]  # noqa: E402

_FMT = "%.17g"  # round-trips float64


repo, out = _path(sys.argv[1]), _path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
divs = json.load(open(repo / "tests/fixture/nclimdiv/divisions.json"))
awc = json.load(open(repo / "tests/fixture/palmer_awc.json"))
fx = repo / "tests/fixture/palmer"
if wanted := os.environ.get("PALMER_DIVISIONS"):
    keep = {item.strip() for item in wanted.split(",")}
    divs = [d for d in divs if d in keep]
# jk_run_all.m pairs temp_c_0101.txt with the first matrix row for the as-published run
if divs[:1] != ["0101"]:
    raise SystemExit("PALMER_DIVISIONS must include 0101")
(out / "divisions.json").write_text(json.dumps({"divisions": divs}) + "\n")
np.savetxt(out / "precip_in.txt", np.stack([np.load(fx / d / "precips.npy").astype(float) for d in divs]), fmt=_FMT)
np.savetxt(out / "pet_in.txt", np.stack([np.load(fx / d / "pet.npy").astype(float) for d in divs]), fmt=_FMT)
np.savetxt(out / "awc.txt", np.array([awc[d] for d in divs]), fmt=_FMT)
# legacy object dtype mixing floats and strings; same parse as tests/test_speibase_reference.py
raw = np.load(fx / "0101" / "temps.npy", allow_pickle=True)
temp_f = np.array([float(str(v).split()[0]) for v in raw], dtype=float)
np.savetxt(out / "temp_c_0101.txt", (temp_f - 32.0) * 5.0 / 9.0, fmt=_FMT)
print(f"{len(divs)} divisions written to {out}")
