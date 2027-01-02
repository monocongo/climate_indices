"""Call one release of climate_indices on every division; ``study.py run`` starts this in that release's environment.

It imports NumPy, the standard library and the release under test, and nothing from the checkout.
A division that raises is recorded and the others still run. It reads ``inputs.npz`` in the current
directory and writes to the run's own directory there, so it takes no path from the command line.

usage: worker.py {R1,R2,R3,Ref,Ref-2021,U-mm,U-in} [--jobs N]
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module, metadata
from pathlib import Path

import numpy as np

START_YEAR, CAL_FIRST, CAL_LAST = 1895, 1931, 1990
MM_PER_INCH = 25.4
SERIES_FILE = "series.npz"
INDEXES = ("pdsi", "phdi", "pmdi", "zindex")
EARLIER_PALMER = "climate_indices.palmer"  # the module of the three earlier releases
# run name -> (release, module, function, factor on precipitation and PET, months of input)
RUNS = {
    "R1": ("1.0.13", EARLIER_PALMER, "pdsi", 1.0, 1536),
    "R2": ("2.4.0", EARLIER_PALMER, "pdsi", 1.0, 1536),
    "R3": ("3.2.0", EARLIER_PALMER, "pdsi", 1.0, 1536),
    "Ref": ("3.4.1", "climate_indices.drought.palmer", "pdsi", 1.0, 1536),
    "Ref-2021": ("3.4.1", "climate_indices.drought.palmer", "pdsi", 1.0, 1524),
    # what the command line of 1.0.13 called: __main__.py line 1164
    "U-mm": ("1.0.13", "climate_indices.indices", "scpdsi", MM_PER_INCH, 1536),
    "U-in": ("1.0.13", "climate_indices.indices", "scpdsi", 1.0, 1536),
}


def write_json(path: Path, document: object) -> None:
    """Write a JSON file in one step, so that an interrupted write leaves no partial file.

    Args:
        path: The file to write.
        document: Any value that ``json`` can serialize.
    """
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    partial.replace(path)


def compute(run: str, precips: np.ndarray, pet: np.ndarray, awc: float) -> list[np.ndarray]:
    """Call the release under test for one division.

    Args:
        run: A key of ``RUNS``.
        precips: Monthly precipitation, in inches.
        pet: Monthly PET, in inches.
        awc: Available water capacity, in inches.

    Returns:
        PDSI, PHDI, PMDI and Z-Index, in that order.
    """
    _, module, name, factor, months = RUNS[run]
    function = getattr(import_module(module), name)
    # copies, so that a release that writes to its input cannot change another run's
    result = function(precips[:months] * factor, pet[:months] * factor, awc, START_YEAR, CAL_FIRST, CAL_LAST)
    # scpdsi() of 1.0.13 puts scPDSI first; pdsi() of 2.4.0 and later puts the parameters last
    first = 1 if name == "scpdsi" else 0
    return [np.asarray(values, dtype=np.float64) for values in result[first : first + 4]]


def division(task: tuple[str, str, np.ndarray, np.ndarray, float]) -> tuple[str, list[np.ndarray] | None, str | None]:
    """Compute one division and catch what it raises.

    Args:
        task: The run, the division, its precipitation, PET and capacity.

    Returns:
        The division, its four series or None, and the exception as text or None.
    """
    run, name, precips, pet, awc = task
    try:
        return name, compute(run, precips, pet, awc), None
    except Exception as error:  # the protocol records any failure and continues
        return name, None, f"{type(error).__name__}: {error}"


def nonfinite_counts(values: np.ndarray) -> dict[str, int]:
    """Count the missing and infinite values that a release returned.

    Args:
        values: One series as returned, before it is padded to the full record.

    Returns:
        The number of NaN and of infinite values.
    """
    return {"nan": int(np.isnan(values).sum()), "infinite": int(np.isinf(values).sum())}


def main(run: str, jobs: int) -> None:
    """Run every division and write ``series.npz`` and ``worker.json``.

    Args:
        run: A key of ``RUNS``.
        jobs: The number of worker processes.

    Raises:
        SystemExit: If the environment holds another release, or the package comes from outside it.
    """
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
    nonfinite: dict[str, dict[str, dict[str, int]]] = {index: {} for index in INDEXES}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, (name, values, error) in enumerate(pool.map(division, tasks, chunksize=4)):
            if values is None:
                errors[name] = str(error)
                continue
            lengths[name] = [v.size for v in values]
            for k, v in enumerate(values):
                if any((counts := nonfinite_counts(v)).values()):
                    nonfinite[INDEXES[k]][name] = counts
                kept = v.reshape(-1)[: series.shape[2]]
                series[k, i, : kept.size] = kept
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / SERIES_FILE, divisions=names, **{index: series[k] for k, index in enumerate(INDEXES)})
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
        "nonfinite": nonfinite,
    }
    write_json(out / "worker.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=RUNS)
    parser.add_argument("--jobs", type=int, default=1)
    arguments = parser.parse_args()
    main(arguments.run, arguments.jobs)
