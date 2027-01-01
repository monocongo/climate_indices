"""Call one release of climate_indices on every division; ``study.py run`` starts this in that release's environment.

It imports NumPy, the standard library and the release under test, and nothing from the checkout.
A division that raises is recorded and the others still run. It reads ``inputs.npz`` in the current
directory and writes to the run's own directory there, so it takes no path from the command line.

usage: worker.py {R1,R2,R3,Ref,Ref-2021,U-mm,U-in}
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module, metadata
from pathlib import Path

import numpy as np

START_YEAR, CAL_FIRST, CAL_LAST = 1895, 1931, 1990
MM_PER_INCH = 25.4
INDEXES = ("pdsi", "phdi", "pmdi", "zindex")
# run name -> (release, module, function, factor on precipitation and PET, months of input)
RUNS = {
    "R1": ("1.0.13", "climate_indices.palmer", "pdsi", 1.0, 1536),
    "R2": ("2.4.0", "climate_indices.palmer", "pdsi", 1.0, 1536),
    "R3": ("3.2.0", "climate_indices.palmer", "pdsi", 1.0, 1536),
    "Ref": ("3.4.1", "climate_indices.drought.palmer", "pdsi", 1.0, 1536),
    "Ref-2021": ("3.4.1", "climate_indices.drought.palmer", "pdsi", 1.0, 1524),
    # what the command line of 1.0.13 called: __main__.py line 1164
    "U-mm": ("1.0.13", "climate_indices.indices", "scpdsi", MM_PER_INCH, 1536),
    "U-in": ("1.0.13", "climate_indices.indices", "scpdsi", 1.0, 1536),
}


def compute(run: str, precips: np.ndarray, pet: np.ndarray, awc: float) -> list[np.ndarray]:
    """PDSI, PHDI, PMDI and Z-Index of one division, in that order."""
    _, module, name, factor, months = RUNS[run]
    function = getattr(import_module(module), name)
    # copies, so that a release that writes to its input cannot change another run's
    result = function(precips[:months] * factor, pet[:months] * factor, awc, START_YEAR, CAL_FIRST, CAL_LAST)
    # scpdsi() of 1.0.13 puts scPDSI first; pdsi() of 2.4.0 and later puts the parameters last
    first = 1 if name == "scpdsi" else 0
    return [np.asarray(values, dtype=np.float64) for values in result[first : first + 4]]


def division(task: tuple[str, str, np.ndarray, np.ndarray, float]) -> tuple[str, list[np.ndarray] | None, str | None]:
    """One division's outputs, or the exception it raised."""
    run, name, precips, pet, awc = task
    try:
        return name, compute(run, precips, pet, awc), None
    except Exception as error:  # the protocol records any failure and continues
        return name, None, f"{type(error).__name__}: {error}"


def main(run: str) -> None:
    """Run every division and write ``series.npz`` and ``worker.json``."""
    release = RUNS[run][0]
    if metadata.version("climate-indices") != release:
        raise SystemExit(f"{run} needs climate-indices {release}; found {metadata.version('climate-indices')}")
    package = Path(str(import_module("climate_indices").__file__)).resolve()
    if not package.is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit(f"climate_indices was imported from {package}, outside this environment")
    out = Path(next(name for name in RUNS if name == run))
    with np.load("inputs.npz") as data:
        names, precips, pet, awc = (data[key] for key in ("divisions", "precips", "pet", "awc"))
    tasks = [(run, str(n), precips[i], pet[i], float(awc[i])) for i, n in enumerate(names)]
    series = np.full((len(INDEXES), len(tasks), precips.shape[1]), np.nan)
    lengths: dict[str, list[int]] = {}
    errors: dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        for i, (name, values, error) in enumerate(pool.map(division, tasks, chunksize=4)):
            if values is None:
                errors[name] = str(error)
                continue
            lengths[name] = [v.size for v in values]
            for k, v in enumerate(values):
                kept = v.reshape(-1)[: series.shape[2]]
                series[k, i, : kept.size] = kept
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "series.npz", divisions=names, **dict(zip(INDEXES, series, strict=True)))
    record = {
        "run": run,
        "release": release,
        "function": ".".join(RUNS[run][1:3]),
        "factor_on_precipitation_and_pet": RUNS[run][3],
        "months_of_input": RUNS[run][4],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {d.metadata["Name"]: d.version for d in metadata.distributions()},
        "numpy_error_policy": np.geterr(),
        "output_lengths": sorted({n for sizes in lengths.values() for n in sizes}),
        "errors": errors,
    }
    (out / "worker.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=RUNS)
    main(parser.parse_args().run)
