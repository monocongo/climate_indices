"""Palmer family performance (REFIMPL-35, issue 1637).

Three layers of speedup are measured separately: algorithmic vectorization (the per-cell loop
against the Spatial Block), the compiled kernel (Python against Rust, one thread), and threading
(disjoint cell blocks on a thread pool). ``scpdsi()``, which stays per location (ADR-0011), is called once per cell. External
implementations are timed on the 344 divisions.

Measurement follows ``docs/research/reference-papers/protocol.md`` C7: a fresh child process per
timed run, warm-up inside the child, at least three repetitions (median, minimum, maximum), the raw
``ru_maxrss`` with its platform unit, and input read timed apart from the computation. Repetitions
of all configurations are interleaved in a fixed order, so execution position is not balanced. A row
whose output fails its equivalence check reports no timing.

Run from the repository root with the extension built (``uv run maturin develop --release``)::

    uv run benchmarks/palmer_performance.py library --work DIR
    uv run benchmarks/palmer_performance.py grid --work DIR --prcp nclimgrid_prcp.nc --tavg nclimgrid_tavg.nc
    uv run benchmarks/palmer_performance.py comparators --work DIR --recipes DIR
    uv run benchmarks/palmer_performance.py report benchmarks/results/palmer_performance_*.json

``--recipes`` holds the work directories ``pdi_f-supplied-dp``, ``jonking93``, ``ktripa`` and
``sibada``, each written by its ``run.sh`` under ``docs/research/reference-papers/containers``;
their outputs are the untimed reference runs.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
import os
import platform
import shutil
import statistics
import subprocess  # nosec B404 # runs this script, git, sysctl and the comparator recipes' own programs
import sys
import tempfile
import time
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "docs/research/reference-papers/containers"
RESULTS = ROOT / "benchmarks/results"

MIN_REPETITIONS = 3
RTOL = ATOL = 1e-10  # the parity tolerance of palmer-rust-parity.md and tests/parity_registry.py
DIVISION_START, DIVISION_CALIBRATION = 1895, (1931, 1990)
SERIES_DIVISION = "0101"
SERIES_CALLS = 20  # one Rust call is under a millisecond, so a series sample is the mean of this many
GRID_START, GRID_CALIBRATION = 1981, (1991, 2020)
GRID_AWC_INCHES = 6.0  # the stand-in of benchmarks/rust_vs_python.py: no pinned AWC exists at 5 km
MM_PER_INCH = 25.4
THREADS = (1, 2, 4, 8)
BLOCKS = (8, 64)  # 8 reproduces the earlier run; 64 lets a pool balance cores of unequal speed
SUBSET_CELLS = 1024
WORKLOADS = ("subset", "pdsi", "scpdsi")  # of the grid command
SEED = 1637
BACKENDS = ("python", "rust")
SINGLE_THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
DOCKER_RUN = ["docker", "run", "--rm", "--platform", "linux/amd64", "--network", "none"]
DOCKER_RUN += [part for name, value in SINGLE_THREAD_ENV.items() for part in ("-e", f"{name}={value}")]
MARK = "RESULT "

Sample = dict[str, Any]


# measurement rules ---------------------------------------------------------


def rss_bytes(raw: int, unit: str) -> int:
    """``ru_maxrss`` in bytes: macOS reports bytes, Linux kibibytes."""
    return raw * {"bytes": 1, "KiB": 1024}[unit]


def maxrss_unit() -> str:
    return "bytes" if sys.platform == "darwin" else "KiB"


def own_maxrss() -> dict[str, Any]:
    import resource

    return {"ru_maxrss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "ru_maxrss_unit": maxrss_unit()}


def summarize(samples: Sequence[Sample], n_series: int, n_months: int) -> dict[str, float | None]:
    """C7 summary of one configuration's repetitions."""
    if len(samples) < MIN_REPETITIONS:
        raise ValueError(f"need at least {MIN_REPETITIONS} repetitions, got {len(samples)}")
    walls = [sample["wall_s"] for sample in samples]
    median = statistics.median(walls)
    peaks = [rss_bytes(s["ru_maxrss_raw"], s["ru_maxrss_unit"]) for s in samples if "ru_maxrss_raw" in s]
    return {
        "median_s": median,
        "min_s": min(walls),
        "max_s": max(walls),
        "series_per_s": n_series / median if n_series else None,
        "cell_months_per_s": n_series * n_months / median if n_series else None,
        "peak_rss_bytes_max": max(peaks) if peaks else None,
    }


def equivalent(reference: np.ndarray, candidate: np.ndarray) -> bool:
    """Same shape, NaN positions and signs, and values within the parity tolerance."""
    if reference.shape != candidate.shape or not np.array_equal(np.isnan(reference), np.isnan(candidate)):
        return False
    finite = ~np.isnan(reference)
    if not np.array_equal(np.signbit(reference[finite]), np.signbit(candidate[finite])):
        return False
    return bool(np.allclose(candidate, reference, rtol=RTOL, atol=ATOL, equal_nan=True))


def untimed(sample: Sample) -> Sample:
    """``sample`` without its clock readings, which a row that failed equivalence must not report."""
    return {key: value for key, value in sample.items() if not key.endswith("_s")}


def timed_save(path: str, array: np.ndarray) -> float:
    """``np.save`` a child's checked output, returning the seconds the write took (page cache, no fsync)."""
    start = time.perf_counter()
    np.save(path, array)
    return time.perf_counter() - start


def finish_row(
    row: dict[str, Any], samples: Sequence[Sample], passed: Sequence[bool | None], n_series: int, n_months: int
) -> dict[str, Any]:
    """One result row; a configuration with any failed equivalence check gets no summary.

    ``passed`` is None for a repetition that computes nothing to check, and such a row records None.
    """
    complete = len(passed) == len(samples)
    verdict = None if complete and all(p is None for p in passed) else complete and all(p is True for p in passed)
    return {
        **row,
        "n_series": n_series,
        "n_months": n_months,
        "samples": [untimed(s) for s in samples] if verdict is False else list(samples),
        "equivalence_passed": verdict,
        "summary": None if verdict is False else summarize(samples, n_series, n_months),
    }


def cell_digest(results: Sequence[Sequence[np.ndarray]]) -> str:
    """SHA-256 of ``(time, cells, 1)`` outputs in cell order, whatever blocks they were computed in."""
    hashers = [hashlib.sha256() for _ in results[0]]
    for block in results:
        for hasher, array in zip(hashers, block, strict=True):
            for start in range(0, array.shape[1], 4096):
                cells = array[:, start : start + 4096].reshape(array.shape[0], -1).T
                hasher.update(np.where(np.isnan(cells), np.nan, cells).tobytes())
    return hashlib.sha256(b"".join(hasher.digest() for hasher in hashers)).hexdigest()


# environment ---------------------------------------------------------------


def _output(*command: str) -> str:
    # GIT_DIR, GIT_WORK_TREE and friends would point git at another repository
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    try:
        done = subprocess.run(command, env=env, capture_output=True, text=True, check=True)  # nosec B603
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return done.stdout.strip()


def hardware() -> dict[str, Any]:
    record: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "logical_cpus": os.cpu_count(),
        "thread_environment": SINGLE_THREAD_ENV,
        "input": "in memory (read, and cut into pool blocks, before the timer)",
    }
    if sys.platform == "darwin":
        record["processor"] = _output("sysctl", "-n", "machdep.cpu.brand_string")
        memory = _output("sysctl", "-n", "hw.memsize")
        record["memory_bytes"] = int(memory) if memory.isdecimal() else None
        levels = _output("sysctl", "-n", "hw.nperflevels")
        record["core_levels"] = [
            {"name": _output("sysctl", "-n", f"hw.perflevel{level}.name"), "physical_cores": int(cores)}
            for level in range(int(levels) if levels.isdecimal() else 0)
            if (cores := _output("sysctl", "-n", f"hw.perflevel{level}.physicalcpu")).isdecimal()
        ]
        record["power"] = (_output("pmset", "-g", "batt").splitlines() or ["unknown"])[0]
    else:
        record["processor"] = platform.processor() or platform.machine()
        record["memory_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return record


def revision() -> dict[str, Any]:
    status = _output("git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no")
    return {
        "commit": _output("git", "-C", str(ROOT), "rev-parse", "HEAD"),
        "dirty": None if status == "unknown" else bool(status),
    }


# library children ----------------------------------------------------------


def path_arg(value: str) -> Path:
    """A command-line path through the intercomparison harness's guard (pythonsecurity:S8707)."""
    sys.path.insert(0, str(ROOT / "intercomparison"))
    import contract  # type: ignore[import-not-found]

    return contract.path_arg(value)


def _grid_module() -> Any:
    """``benchmarks/rust_vs_python.py``, whose backend switch, error policy and kernel recorder are reused."""
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import rust_vs_python

    return rust_vs_python


@contextmanager
def _backend(backend: str) -> Iterator[None]:
    bench = _grid_module()
    # two INFO events per call at the default level would be a large part of a Rust per-cell loop
    logging.getLogger("climate_indices").setLevel(logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with bench.native_policy(), bench.python_backend() if backend == "python" else nullcontext():
            yield


@contextmanager
def _stage_timers(module: Any, stages: dict[str, tuple[str, ...]]) -> Iterator[dict[str, float]]:
    """Sum the wall clock inside each stage's functions, which ``module`` must look up as globals."""
    seconds = dict.fromkeys(stages, 0.0)
    originals = {name: getattr(module, name) for names in stages.values() for name in names}

    def timed(stage: str, function: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                seconds[stage] += time.perf_counter() - start

        return call

    for stage, names in stages.items():
        for name in names:
            setattr(module, name, timed(stage, originals[name]))
    try:
        yield seconds
    finally:
        for name, function in originals.items():
            setattr(module, name, function)


def _require_kernels(run: Callable[[], Any], entry_name: str, block: bool) -> None:
    """Stop unless ``run`` reaches every Rust kernel of the registry entry: a fallback is silent."""
    from climate_indices.drought import palmer

    bench = _grid_module()
    entry = bench.parity_registry.ENTRIES_BY_NAME[entry_name]
    needed = entry.spatial_kernels if block and entry.spatial_kernels is not None else entry.kernels
    recorder = bench.KernelTimer(bench.require_native())
    original, palmer._native = palmer._native, recorder
    try:
        run()
    finally:
        palmer._native = original
    if missing := needed - recorder.calls:
        raise SystemExit(f"Rust kernels not reached: {sorted(missing)}")


def _timed_palmer(
    run: Callable[[], Any], warm: Callable[[], Any], backend: str, index: str, block: bool, calls: int = 1
) -> tuple[Any, Sample]:
    """Warm up, then time ``calls`` of ``run`` through one backend; wall and stage seconds are per call."""
    from climate_indices.drought import palmer

    stages = {"water_balance_s": ("_calc_water_balances",), "recursion_s": ("_pdi_recursion", "_selfcal_recursion")}
    with _backend(backend):
        if backend == "rust":
            _require_kernels(warm, f"palmer_{index}", block)
        else:
            warm()
        with _stage_timers(palmer, stages) as seconds:
            start = time.perf_counter()
            for _ in range(calls):
                result = run()
            wall = time.perf_counter() - start
        if unreached := [name for name, value in seconds.items() if not value]:
            raise SystemExit(f"stage timers recorded nothing, so the call path changed: {unreached}")
    sample = {"wall_s": wall / calls, **own_maxrss(), **{name: value / calls for name, value in seconds.items()}}
    return result, sample


def child_library(spec: dict[str, Any]) -> Sample:
    """One series, or the 344 divisions as a per-division loop or one Spatial Block."""
    from climate_indices.drought import palmer

    start = time.perf_counter()
    fixtures = ROOT / "tests/fixture"
    divisions = json.loads((fixtures / "nclimdiv/divisions.json").read_text())
    if spec["workload"] == "series":
        divisions = [SERIES_DIVISION]
    awc_by_division = json.loads((fixtures / "palmer_awc.json").read_text())
    awc = np.array([awc_by_division[d] for d in divisions], dtype=np.float64)
    precip = np.stack([np.load(fixtures / "palmer" / d / "precips.npy").astype(np.float64) for d in divisions], axis=1)
    pet = np.stack([np.load(fixtures / "palmer" / d / "pet.npy").astype(np.float64) for d in divisions], axis=1)
    load = time.perf_counter() - start

    public = getattr(palmer, spec["index"])
    years = (DIVISION_START, *DIVISION_CALIBRATION)
    block = spec["mode"] == "block"
    if block:

        def run() -> Any:
            return public(precip[:, :, None], pet[:, :, None], awc[:, None], *years, spatial_time_major=True)

        warm = run

        def assemble(out: Any) -> np.ndarray:
            return np.stack([a[:, :, 0].T for a in out[:4]])

    else:
        columns = [(np.ascontiguousarray(precip[:, i]), np.ascontiguousarray(pet[:, i])) for i in range(len(divisions))]

        def run(count: int = len(divisions)) -> Any:
            return [public(p, e, float(a), *years) for (p, e), a in zip(columns[:count], awc, strict=False)]

        def warm() -> Any:
            return run(1)

        def assemble(out: Any) -> np.ndarray:
            return np.stack([np.stack([cell[k] for cell in out]) for k in range(4)])

    calls = SERIES_CALLS if spec["workload"] == "series" else 1
    result, sample = _timed_palmer(run, warm, spec["backend"], spec["index"], block, calls)
    return {**sample, "load_s": load, "write_s": timed_save(spec["out"], assemble(result))}


def _scpdsi_cells(precip: np.ndarray, pet: np.ndarray, years: tuple[int, ...]) -> tuple[np.ndarray, ...]:
    """``scpdsi()`` once per cell of ``(cells, time)`` inputs, returned as ``(time, cells, 1)`` outputs.

    Contiguous inputs make each cell's series a view, so the timed calls copy nothing. A cell that cannot
    be calibrated stays NaN.
    """
    from climate_indices.drought import palmer
    from climate_indices.exceptions import ConvergenceError, InsufficientDataError

    outputs = np.full((4, *precip.shape[::-1], 1), np.nan)
    for cell, (p, e) in enumerate(zip(precip, pet, strict=True)):
        try:
            result = palmer.scpdsi(p, e, GRID_AWC_INCHES, *years)
        except (ConvergenceError, InsufficientDataError):
            continue
        outputs[:, :, cell, 0] = result[:4]
    return tuple(outputs)


def _grid_builder(
    precip: np.ndarray, pet: np.ndarray, which: str, years: tuple[int, ...]
) -> Callable[[np.ndarray | slice], Callable[[], Any]]:
    """Cut the cells at ``index`` from ``(time, cells, 1)`` inputs now; the returned call only computes."""
    from climate_indices.drought import palmer

    def build(index: np.ndarray | slice) -> Callable[[], Any]:
        if which == "scpdsi":
            series = [np.ascontiguousarray(a[:, index, 0].T) for a in (precip, pet)]
            return lambda: _scpdsi_cells(*series, years)
        p, e = np.ascontiguousarray(precip[:, index]), np.ascontiguousarray(pet[:, index])
        return lambda: palmer.pdsi(p, e, GRID_AWC_INCHES, *years, spatial_time_major=True)[:4]

    return build


def _pdsi_loop(
    precip: np.ndarray, pet: np.ndarray, years: tuple[int, ...]
) -> tuple[Callable[[], Any], Callable[[], Any]]:
    """The per-cell ``pdsi()`` loop and its one-cell warm-up, over series cut before the timer."""
    from climate_indices.drought import palmer

    columns = [(precip[:, i, 0].copy(), pet[:, i, 0].copy()) for i in range(precip.shape[1])]

    def one(p: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, ...]:
        return palmer.pdsi(p, e, GRID_AWC_INCHES, *years)[:4]

    def run() -> Any:
        return [tuple(a[:, None, None] for a in one(p, e)) for p, e in columns]

    return run, lambda: one(*columns[0])


def _timed_pool(
    build: Callable[[np.ndarray | slice], Callable[[], Any]], cells: int, spec: dict[str, Any], which: str
) -> tuple[Any, Sample]:
    """Time disjoint blocks on a thread pool.

    Stage seconds summed across threads are not a wall clock, so a pooled sample records none.
    """
    bench = _grid_module()
    threads = spec["threads"]
    warm = build(slice(0, 1 if which == "scpdsi" else 64))
    run = bench.pooled(build, cells, spec["blocks"], threads)
    # warm up through the pool: a worker thread, not this one, must reach the kernels
    pooled_warm = bench.pooled(lambda _: warm, threads, threads, threads)
    with _backend(spec["backend"]):
        if spec["backend"] == "rust":
            _require_kernels(pooled_warm, f"palmer_{which}", which == "pdsi")
        else:
            pooled_warm()
        start = time.perf_counter()
        result = run()
        return result, {"wall_s": time.perf_counter() - start, **own_maxrss()}


def child_grid(spec: dict[str, Any]) -> Sample:
    """T4 cells: ``pdsi()`` as a per-cell loop, one block or pooled blocks; ``scpdsi()`` per cell, serial or pooled."""
    start = time.perf_counter()
    prefix = "subset_" if spec["workload"] == "subset" else ""
    precip = np.load(Path(spec["work"]) / f"{prefix}precip_in.npy")
    pet = np.load(Path(spec["work"]) / f"{prefix}pet_in.npy")
    load = time.perf_counter() - start
    cells = precip.shape[1]
    years = (GRID_START, *GRID_CALIBRATION)
    which, mode = spec.get("index", "pdsi"), spec["mode"]
    build = _grid_builder(precip, pet, which, years)

    if mode == "pool":
        result, sample = _timed_pool(build, cells, spec, which)
    else:
        if mode == "loop" and which == "pdsi":
            run, warm = _pdsi_loop(precip, pet, years)
        else:
            eager = build(slice(None))
            warm = build(slice(0, 1 if which == "scpdsi" else 64))

            def run() -> Any:
                return [eager()]

        result, sample = _timed_palmer(run, warm, spec["backend"], which, mode == "block")
    if which == "scpdsi":
        sample["failed_cells"] = sum(int(np.isnan(r[0]).all(axis=0).sum()) for r in result)
    if "out" in spec:
        output = np.stack([np.concatenate([r[k] for r in result], axis=1) for k in range(4)])
        sample["write_s"] = timed_save(spec["out"], output)
    return {**sample, "load_s": load, "digest": cell_digest(result), "n_cells": cells}


KTRIPA_OUTPUTS = ("pdsi", "zindex", "phdi", "pmdi")


def child_ktripa(spec: dict[str, Any]) -> Sample:
    """``ktripa/scpdsi-tools`` ``scpdsi()`` per division, as ``containers/palmer-ktripa/run_all.py`` calls it."""
    start = time.perf_counter()
    sys.path.insert(0, spec["upstream"])
    import pandas as pd
    import scpdsi_tools  # type: ignore[import-not-found]

    fixtures = ROOT / "tests/fixture"
    divisions = json.loads((fixtures / "nclimdiv/divisions.json").read_text())
    awc = json.loads((fixtures / "palmer_awc.json").read_text())
    inputs = [
        tuple(np.load(fixtures / "palmer" / d / f"{name}.npy").astype(float) for name in ("precips", "pet"))
        for d in divisions
    ]
    dates = pd.date_range("1895-01-01", periods=1536, freq="MS")
    load = time.perf_counter() - start

    def one(i: int) -> Any:
        p, e = inputs[i]
        return scpdsi_tools.scpdsi(
            p,
            e,
            dates,
            awc[divisions[i]],
            "monthly",
            calibration_start="1931-01-01",
            calibration_end="1990-12-31",
            units="inch",
        )

    one(0)
    with _stage_timers(
        scpdsi_tools, {"water_balance_s": ("_water_balance",), "recursion_s": ("_recursion",)}
    ) as seconds:
        start = time.perf_counter()
        outputs = [one(i) for i in range(len(divisions))]
        wall = time.perf_counter() - start
    if unreached := [name for name, value in seconds.items() if not value]:
        raise SystemExit(f"ktripa stage timers recorded nothing: {unreached}")
    sample = {"wall_s": wall, **own_maxrss(), **seconds}
    output = np.stack([np.stack([o[k].to_numpy() for o in outputs]) for k in KTRIPA_OUTPUTS])
    return {**sample, "load_s": load, "write_s": timed_save(spec["out"], output)}


CHILDREN = {"library": child_library, "grid": child_grid, "ktripa": child_ktripa}


# parent --------------------------------------------------------------------


def spawn(spec: dict[str, Any]) -> Sample:
    """Run one child in a fresh interpreter and return the sample it prints."""
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "_child", json.dumps(spec)]
    done = subprocess.run(command, capture_output=True, text=True, env={**os.environ, **SINGLE_THREAD_ENV})  # nosec B603
    marked = [line for line in done.stdout.splitlines() if line.startswith(MARK)]
    if done.returncode or not marked:
        raise SystemExit(f"child failed ({done.returncode}) for {spec}:\n{done.stdout[-2000:]}\n{done.stderr[-4000:]}")
    return json.loads(marked[-1][len(MARK) :])


def timed_process(command: Sequence[str], cwd: Path | None = None) -> tuple[str, Sample]:
    """Wall clock and peak memory of one external program, for implementations that cannot self-report."""
    with tempfile.TemporaryFile("w+") as output:
        start = time.perf_counter()
        child = subprocess.Popen(  # nosec B603
            command, cwd=cwd, stdout=output, stderr=subprocess.STDOUT, env={**os.environ, **SINGLE_THREAD_ENV}
        )
        _, status, usage = os.wait4(child.pid, 0)
        wall = time.perf_counter() - start
        child.returncode = os.waitstatus_to_exitcode(status)
        output.seek(0)
        text = output.read()
    if child.returncode:
        raise SystemExit(f"{command} failed ({child.returncode}):\n{text[-4000:]}")
    return text, {"wall_s": wall, "ru_maxrss_raw": usage.ru_maxrss, "ru_maxrss_unit": maxrss_unit()}


Job = tuple[dict[str, Any], Callable[[], tuple[Sample, bool | None]], int, int]


def write_json(path: Path, record: dict[str, Any], replace: bool = True) -> None:
    """Write ``record`` whole or not at all; with ``replace`` false, never over an existing file."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False) as handle:
        handle.write(json.dumps(record, indent=1) + "\n")
    temporary = Path(handle.name)
    try:
        temporary.chmod(0o644)
        # a hard link fails on an existing name, so two runs cannot overwrite each other's results
        (os.replace if replace else os.link)(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run_jobs(
    jobs: Sequence[Job], repetitions: int, keep: Callable[[list[dict[str, Any]]], None] = lambda rows: None
) -> list[dict[str, Any]]:
    """Repeat every job, running each once per repetition in the same fixed order.

    Slow drift (clock, thermal) is spread across configurations, but each keeps its position and
    predecessor in every repetition, so position effects are not balanced.

    ``keep`` receives the raw samples so far after each one, so a later failure loses none of them.
    """
    if repetitions < MIN_REPETITIONS:
        raise SystemExit(f"--repeat must be at least {MIN_REPETITIONS}")
    samples: list[list[Sample]] = [[] for _ in jobs]
    passed: list[list[bool | None]] = [[] for _ in jobs]
    for repetition in range(repetitions):
        for number, (row, job, _, _) in enumerate(jobs):
            sample, ok = job()
            samples[number].append(sample)
            passed[number].append(ok)
            wall = "" if ok is False else f"{sample['wall_s']:.4g} s "
            print(f"[{repetition + 1}/{repetitions}] {row} {wall}equivalent={ok}", flush=True)
            keep(
                [
                    {
                        **job[0],
                        "samples": [untimed(s) for s in samples[i]] if False in passed[i] else samples[i],
                        "checks": passed[i],
                    }
                    for i, job in enumerate(jobs)
                ]
            )
    return [
        finish_row(row, samples[number], passed[number], n_series, n_months)
        for number, (row, _, n_series, n_months) in enumerate(jobs)
    ]


def run_and_publish(record: dict[str, Any], jobs: Sequence[Job], repetitions: int, checkpoint: Path, out: Path) -> None:
    """Run the jobs into ``out``; until then ``checkpoint`` holds every completed sample, marked incomplete."""

    def keep(rows: list[dict[str, Any]]) -> None:
        write_json(checkpoint, {**record, "complete": False, "rows": rows})

    try:
        record["rows"] = run_jobs(jobs, repetitions, keep)
        write_json(out, record, replace=False)
    except BaseException:
        if checkpoint.exists():
            print(f"completed samples are kept in {checkpoint}", file=sys.stderr)
        raise
    checkpoint.unlink(missing_ok=True)


def library_jobs(work: Path) -> list[Job]:
    jobs: list[Job] = []
    for workload, index, modes in (
        ("series", "pdsi", ("loop",)),
        ("series", "scpdsi", ("loop",)),
        ("divisions", "pdsi", ("loop", "block")),
        ("divisions", "scpdsi", ("loop",)),  # scpdsi() is per location (ADR-0011)
    ):
        references = {}
        for backend in BACKENDS:
            out = work / f"ref-{workload}-{index}-{backend}.npy"
            spawn(
                {
                    "child": "library",
                    "workload": workload,
                    "index": index,
                    "mode": "loop",
                    "backend": backend,
                    "out": str(out),
                }
            )
            references[backend] = np.load(out)
        for mode in modes:
            for backend in BACKENDS:
                spec = {
                    "child": "library",
                    "workload": workload,
                    "index": index,
                    "mode": mode,
                    "backend": backend,
                    "out": str(work / "timed.npy"),
                }

                def job(spec: dict[str, Any] = spec, refs: dict[str, np.ndarray] = references) -> tuple[Sample, bool]:
                    sample = spawn(spec)
                    result = np.load(spec["out"])
                    return sample, equivalent(refs[spec["backend"]], result) and equivalent(refs["python"], result)

                row = {
                    "workload": workload,
                    "implementation": "climate_indices",
                    "index": index,
                    "mode": mode,
                    "backend": backend,
                }
                jobs.append((row, job, references["python"].shape[1], references["python"].shape[2]))
    return jobs


def prepare_grid(cache: Path, work: Path, prcp: Path, tavg: Path) -> dict[str, Any]:
    """Verify the T4 tier by its content digest and prepare its land cells with one Thornthwaite PET for all runs."""
    sys.path.insert(0, str(ROOT / "intercomparison"))
    import t4_nclimgrid  # type: ignore[import-not-found]
    import xarray as xr

    from climate_indices.drought import eto

    tier = cache / "tier.nc"
    if not tier.exists() and t4_nclimgrid.main(
        ["prepare", "--prcp", str(prcp), "--tavg", str(tavg), "--out", str(tier)]
    ):
        raise SystemExit("the T4 tier did not verify")
    expected = json.loads(t4_nclimgrid.PROVENANCE_PATH.read_text())["checksum_sha256"]
    found = t4_nclimgrid.tier_summary(tier, tier)["content_sha256"]  # a cached tier is checked too
    if found != expected:
        raise SystemExit(f"{tier}: content digest {found} is not the recorded T4 digest {expected}")
    with xr.open_dataset(tier) as dataset:
        window = dataset[["prcp", "tavg"]].sel(time=slice(t4_nclimgrid.START, t4_nclimgrid.END))
        window = window.transpose(*t4_nclimgrid.DIMS)
        land = t4_nclimgrid.land_mask(window["prcp"])
        latitude = window["lat"].values.astype(np.float64)

        def land_values(name: str) -> np.ndarray:
            values = window[name].values[:, land].astype("<f4")
            values[~np.isfinite(values)] = np.nan
            return values.astype(np.float64)[:, :, None]

        precip_in = land_values("prcp") / MM_PER_INCH
        temperature = land_values("tavg")
    cell_latitude = np.broadcast_to(latitude[:, None], land.shape)[land]
    with _backend("python"):
        pet = eto.eto_thornthwaite(temperature, cell_latitude[:, None], GRID_START, spatial_time_major=True)
    del temperature
    # the subset's own files, so its children never load the grid: random cells touch nearly every
    # page of a time-major file, so memory-mapping it would save nothing
    keep = np.sort(np.random.default_rng(SEED).choice(precip_in.shape[1], SUBSET_CELLS, replace=False))
    for name, values in (("precip_in", precip_in), ("pet_in", pet / MM_PER_INCH)):
        np.save(work / f"{name}.npy", np.ascontiguousarray(values))
        np.save(work / f"subset_{name}.npy", np.ascontiguousarray(values[:, keep]))
    return {
        "tier": "T4/nclimgrid",
        "content_sha256": found,
        "land_cells": int(land.sum()),
        "months": int(precip_in.shape[0]),
        "non_finite_precip": int((~np.isfinite(precip_in)).sum()),
        "non_finite_pet": int((~np.isfinite(pet)).sum()),
        "pet": "Thornthwaite from the tier's tavg, computed once (Python path) and supplied to every run",
        "awc_inches": GRID_AWC_INCHES,
        "calibration": GRID_CALIBRATION,
    }


def _grid_references(work: Path, base: dict[str, Any], backends: Sequence[str]) -> dict[str, Any]:
    """Each backend's untimed reference: the subset's outputs, or a full grid's digest."""
    references: dict[str, Any] = {}
    for backend in backends:
        spec = {**base, "mode": "block" if base["index"] == "pdsi" else "loop", "backend": backend}
        if base["workload"] == "subset":
            out = work / f"ref-subset-{base['index']}-{backend}.npy"
            spawn({**spec, "mode": "loop", "out": str(out)})
            references[backend] = np.load(out)
        else:
            references[backend] = spawn(spec)["digest"]
    return references


def _grid_job(
    work: Path, base: dict[str, Any], references: dict[str, Any], backend: str, configuration: tuple[str, int, int]
) -> tuple[dict[str, Any], Callable[[], tuple[Sample, bool]]]:
    """One configuration's result row and the call that samples and checks it."""
    mode, threads, blocks = configuration
    subset = base["workload"] == "subset"
    spec = {**base, "mode": mode, "threads": threads, "blocks": blocks, "backend": backend}
    row: dict[str, Any] = {
        "workload": base["workload"],
        "implementation": "climate_indices",
        "index": base["index"],
        "mode": mode,
        "backend": backend,
    }
    if mode == "pool":
        row.update(threads=threads, blocks=blocks)
    if subset:
        spec["out"] = str(work / "timed.npy")
    else:
        # what this row is compared with; no python entry means the backend against itself
        row["reference_sha256"] = {b: references[b] for b in sorted(references.keys() & {"python", backend})}

    def job() -> tuple[Sample, bool]:
        sample = spawn(spec)
        # the Python reference where there is one, else the same backend's
        own, other = references[backend], references.get("python", references[backend])
        if subset:
            result = np.load(spec["out"])
            return sample, equivalent(own, result) and equivalent(other, result)
        # a full-grid output is gigabytes: byte identity with the references, which
        # palmer-rust-parity.md reports on macOS arm64. Elsewhere the Rust pdsi rows would fail here.
        return sample, sample["digest"] == own == other

    return row, job


def grid_jobs(work: Path, months: int, cells: int, workloads: Sequence[str] = WORKLOADS) -> list[Job]:
    """``subset`` compares paths and backends; ``pdsi`` and ``scpdsi`` run the full grid."""
    pooled_pdsi = [("block", 0, 0)] + [("pool", t, b) for b in BLOCKS for t in THREADS]
    # name -> (cells to time, index, backends, configurations as (mode, threads, blocks))
    groups = {
        "subset": [
            ("subset", "pdsi", BACKENDS, [("loop", 0, 0), ("block", 0, 0)]),
            ("subset", "scpdsi", BACKENDS, [("loop", 0, 0)]),
        ],
        "pdsi": [("grid", "pdsi", BACKENDS, pooled_pdsi)],
        # a full-grid scpdsi() on the Python path takes hours, so the backends are compared on the subset
        "scpdsi": [("grid", "scpdsi", ("rust",), [("pool", t, max(BLOCKS)) for t in THREADS])],
    }
    jobs: list[Job] = []
    for workload, index, backends, configurations in (group for name in workloads for group in groups[name]):
        n_cells = SUBSET_CELLS if workload == "subset" else cells
        base = {"child": "grid", "work": str(work), "workload": workload, "index": index}
        references = _grid_references(work, base, backends)
        for configuration in configurations:
            for backend in backends:
                row, job = _grid_job(work, base, references, backend, configuration)
                jobs.append((row, job, n_cells, months))
    return jobs


def recipe_records(recipes: Path) -> dict[str, Any]:
    """Each recipe's provenance, after checking that it ran on all the fixture divisions in the expected mode."""
    expected = sorted(json.loads((ROOT / "tests/fixture/nclimdiv/divisions.json").read_text()))
    records: dict[str, Any] = {}
    for name, folder, listing in (
        ("pdi_f-supplied-dp", "run", "run"),
        ("jonking93", "out", "data"),
        ("ktripa", "out", "out"),
        ("sibada", "out", "data"),
    ):
        provenance = recipes / name / folder / "provenance.json"  # written last by a complete run
        divisions = recipes / name / listing / "divisions.json"
        if not provenance.exists() or not divisions.exists():
            raise SystemExit(f"{recipes / name}: not a complete recipe run")
        if sorted(json.loads(divisions.read_text())["divisions"]) != expected:
            raise SystemExit(
                f"{divisions}: not the {len(expected)} fixture divisions; unset PALMER_DIVISIONS and rerun"
            )
        records[name] = json.loads(provenance.read_text())
    if records["pdi_f-supplied-dp"].get("mode") != "supplied-dp":
        raise SystemExit("pdi_f-supplied-dp was not built in supplied-dp mode")
    verify_recipe_artifacts(recipes, records)
    return records


def _recipe_pin(name: str, key: str) -> str:
    prefix = f"{key}="
    script = RECIPES / f"palmer-{name}/run.sh"
    pin = next(
        (line.removeprefix(prefix).split() for line in script.read_text().splitlines() if line.startswith(prefix)), []
    )
    if not pin:
        raise SystemExit(f"{script}: missing {key} pin")
    return pin[0]


def verify_recipe_artifacts(recipes: Path, records: dict[str, Any]) -> None:
    """Refuse missing or changed executables and check live source trees against the committed pins."""
    sys.path.insert(0, str(RECIPES))
    from _provenance import artifact_sha256  # type: ignore[import-not-found]

    for name in ("jonking93", "ktripa", "sibada"):
        pin = _recipe_pin(name, "UPSTREAM_SHA")
        if records[name].get("upstream_commit") != pin:
            raise SystemExit(f"{name}: recorded upstream commit does not match the recipe pin; rerun the recipe")
        if name != "sibada":
            git = ("git", "-C", str(recipes / name / "upstream"))
            if _output(*git, "rev-parse", "HEAD") != pin or _output(
                *git, "status", "--porcelain", "--untracked-files=all", "--ignored"
            ):
                raise SystemExit(f"{name}: upstream checkout is not at the clean pinned revision; rerun the recipe")
    for name, relative, field in (
        ("pdi_f-supplied-dp", "run/pdi", "pdi_executable_sha256"),
        ("sibada", "rlib/scPDSI", "scpdsi_artifact_sha256"),
        ("sibada", "rlib/Rcpp", "rcpp_artifact_sha256"),
    ):
        path = recipes / name / relative
        try:
            matches = field in records[name] and artifact_sha256(path) == records[name][field]
        except OSError:
            matches = False
        if not matches:
            raise SystemExit(f"{path}: fingerprint missing or changed; rerun the recipe")


def pinned_image(provenance: Any) -> str:
    """The committed jonking93 recipe's image; a run recording any other image is refused before docker."""
    pinned = _recipe_pin("jonking93", "IMAGE")
    try:
        found = _find(provenance, "image")
    except KeyError:
        raise SystemExit("jonking93 provenance has no image pin; rerun the recipe") from None
    if found != pinned:
        raise SystemExit(f"jonking93 provenance names image {found!r}, not the recipe's {pinned!r}")
    return pinned


def comparator_jobs(work: Path, recipes: Path) -> list[Job]:
    """The external implementations on the 344 divisions, each against its recipe's own untimed run."""
    jobs: list[Job] = []
    n_series, n_months = 344, 1536

    def add(implementation: str, index: str, job: Callable[[], tuple[Sample, bool | None]], mode: str = "loop") -> None:
        row = {"workload": "divisions", "implementation": implementation, "index": index, "mode": mode}
        jobs.append((row, job, n_series, n_months))

    # NCEI pdi.f: one program, text in and text out, so computation, read and write are not separable
    pdi = recipes / "pdi_f-supplied-dp/run"

    def pdi_f() -> tuple[Sample, bool]:
        scratch = work / "pdi"
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.copytree(pdi, scratch)
        outputs = [f"fort.{unit}" for unit in (21, 22, 23, 24)]
        timed_process([str(scratch / "pdi")], scratch)  # warm-up: file cache
        for name in outputs:
            (scratch / name).unlink()
        _, sample = timed_process([str(scratch / "pdi")], scratch)
        sample["stages"] = "not separable; wall clock includes process start and text input and output"
        return sample, all((scratch / name).read_bytes() == (pdi / name).read_bytes() for name in outputs)

    add("ncei-pdi.f", "pdsi", pdi_f, mode="program")

    jonking = recipes / "jonking93"
    image_name = pinned_image(json.loads((jonking / "out/provenance.json").read_text()))

    def jonking93() -> tuple[Sample, bool]:
        out = work / "jonking"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir()
        script = work / "jk_time.m"
        script.write_text(jonking_timing_script((RECIPES / "palmer-jonking93/jk_run_all.m").read_text()))
        done = subprocess.run(  # nosec B603 # docker from PATH, the recipe's pinned image, no network
            [*DOCKER_RUN, "--user", f"{os.getuid()}:{os.getgid()}",
             "-v", f"{jonking / 'upstream'}:/work/upstream:ro", "-v", f"{jonking / 'data'}:/work/data:ro",
             "-v", f"{out}:/work/out", "-v", f"{script}:/work/jk_time.m:ro",
             image_name, "octave-cli", "--no-gui", "/work/jk_time.m"],
            capture_output=True,
            text=True,
        )  # fmt: skip
        if done.returncode:
            raise SystemExit(f"jonking93 failed ({done.returncode}):\n{done.stderr[-4000:]}")
        text = done.stdout
        marked = [line for line in text.splitlines() if line.startswith(MARK)]
        sample = json.loads(marked[-1][len(MARK) :])
        sample["emulation"] = "linux/amd64 image on the host"
        same = all(
            (out / f"supplied_pe_{name}.txt").read_bytes() == (jonking / f"out/supplied_pe_{name}.txt").read_bytes()
            for name in ("X", "Xm", "Z")
        )
        return sample, same

    add("jonking93", "pdsi", jonking93)

    ktripa = recipes / "ktripa"

    def ktripa_job() -> tuple[Sample, bool]:
        out = work / "ktripa.npy"
        sample = spawn({"child": "ktripa", "upstream": str(ktripa / "upstream"), "out": str(out)})
        result = np.load(out)
        reference = np.stack([np.loadtxt(ktripa / f"out/{name}.txt") for name in KTRIPA_OUTPUTS])
        return sample, equivalent(reference, result)

    add("ktripa/scpdsi-tools", "scpdsi", ktripa_job)

    sibada = recipes / "sibada"
    for index in ("pdsi", "scpdsi"):

        def sibada_job(index: str = index) -> tuple[Sample, bool]:
            out = work / f"sibada-{index}.txt"
            text, process = timed_process(
                [
                    "Rscript",
                    "--vanilla",
                    str(RECIPES / "palmer-sibada/run.R"),
                    str(sibada / "rlib"),
                    str(sibada / "data"),
                    str(out),
                    index,
                ]
            )
            marked = [line for line in text.splitlines() if line.startswith(MARK)]
            sample = {**process, **json.loads(marked[-1][len(MARK) :]), "process_wall_s": process["wall_s"]}
            return sample, out.read_bytes() == (sibada / f"out/{index}.txt").read_bytes()

        add("Sibada/scPDSI", index, sibada_job)

    # start-up of each runtime, reported apart from the computation
    starts = {
        "climate_indices": [sys.executable, "-c", "import climate_indices.drought.palmer"],
        "ktripa/scpdsi-tools": [sys.executable, "-B", "-c", f"import sys; sys.path.insert(0, {str(ktripa / 'upstream')!r}); import scpdsi_tools"],
        "Sibada/scPDSI": ["Rscript", "--vanilla", "-e", f"lib <- {json.dumps(str(sibada / 'rlib'))}; .libPaths(c(lib, .libPaths())); library(scPDSI, lib.loc = lib)"],
        "jonking93": [*DOCKER_RUN, image_name, "octave-cli", "--no-gui", "--eval", "1;"],
    }  # fmt: skip
    for implementation, command in starts.items():

        def startup(command: list[str] = command) -> tuple[Sample, None]:
            _, sample = timed_process(command)
            if command[0] == "docker":
                del sample["ru_maxrss_raw"]  # the docker client's memory, not the runtime's
            return sample, None  # nothing is computed, so there is no output to compare

        row = {"workload": "divisions", "implementation": implementation, "index": "none", "mode": "start-up"}
        jobs.append((row, startup, 0, 0))
    return jobs


def _find(record: Any, key: str) -> str:
    """The value of ``key`` anywhere in a recipe's provenance record."""
    if isinstance(record, dict):
        if isinstance(value := record.get(key), str):
            return value
        record = list(record.values())
    if isinstance(record, list):
        for item in record:
            try:
                return _find(item, key)
            except KeyError:
                continue
    raise KeyError(key)


def jonking_timing_script(driver: str) -> str:
    """The recipe driver's own compute loop, with timers; its reading and writing stay outside them."""
    head, start_marker, rest = driver.partition("X = nan(nDiv, nTime);")
    loop, end_marker, _ = rest.partition("% -double writes 16 digits")
    if not start_marker or not end_marker:
        raise SystemExit("jk_run_all.m changed: timing boundary marker missing")
    loop = start_marker + loop
    load_start, load_end = "Pin  = load(", "nDiv = size("
    if load_start not in head or load_end not in head:
        raise SystemExit("jk_run_all.m changed: input read boundary marker missing")
    head = head.replace(load_start, f"t_load = tic;\n{load_start}", 1)
    head = head.replace(load_end, f"load_s = toc(t_load);\n{load_end}", 1)
    found = [loop.count(text) for text in ("for k = 1:nDiv", "s = soilMoisture(", "[x, xm] = zPDSI(")]
    if found != [1, 4, 1]:  # three soilMoisture calls run; the fourth is the JK_ONE_RUN branch
        raise SystemExit(f"jk_run_all.m changed: expected 1 loop, 4 soilMoisture and 1 zPDSI calls, found {found}")
    body = []
    for line in loop.splitlines():
        stripped = line.strip()
        if stripped.startswith("s = soilMoisture("):
            line = f"  tw = tic; {stripped} t_wb = t_wb + toc(tw);"
        elif stripped.startswith("[x, xm] = zPDSI("):
            line = f"  tr = tic; {stripped} t_rec = t_rec + toc(tr);"
        elif stripped.startswith("if mod(k, 50) == 0, printf("):
            continue  # keep progress output outside the computation time
        body.append(line)
    loop = "\n".join(body)
    warm = loop.replace("for k = 1:nDiv", "for k = 1:1")
    return "\n".join(
        [
            head,
            "t_wb = 0; t_rec = 0;",
            warm,
            "t_wb = 0; t_rec = 0; t0 = tic;",
            loop,
            "wall = toc(t0);",
            "status = fileread('/proc/self/status');",
            "peak = str2double(regexp(status, 'VmHWM:\\s*(\\d+)', 'tokens', 'once'){1});",
            "t_write = tic;",
            "save('-ascii', '-double', '/work/out/supplied_pe_X.txt', 'X');",
            "save('-ascii', '-double', '/work/out/supplied_pe_Xm.txt', 'Xm');",
            "save('-ascii', '-double', '/work/out/supplied_pe_Z.txt', 'Zall');",
            "write_s = toc(t_write);",
            f'printf([\'{MARK}{{"wall_s": %.6f, "water_balance_s": %.6f, "recursion_s": %.6f, \' ...',
            '       \'"load_s": %.6f, "write_s": %.6f, "ru_maxrss_raw": %d, "ru_maxrss_unit": "KiB"}\\n\'], ...',
            "       wall, t_wb, t_rec, load_s, write_s, peak);",
            "",
        ]
    )


def _measured_cells(row: dict[str, Any]) -> list[str]:
    """A report row's timing, throughput, memory and stage columns."""
    summary = row["summary"]
    if summary is None:
        return ["FAILED EQUIVALENCE"] + [""] * 7
    keys = ("median_s", "min_s", "max_s", "series_per_s", "cell_months_per_s")
    cells = ["" if summary[key] is None else f"{summary[key]:.4g}" for key in keys]
    peak = summary["peak_rss_bytes_max"]
    cells.append("" if peak is None else f"{peak / 2**20:.0f}")
    for stage in ("water_balance_s", "recursion_s"):
        values = [sample[stage] for sample in row["samples"] if stage in sample]
        cells.append(f"{statistics.median(values):.4g}" if any(values) else "")
    return cells


def report(paths: Sequence[Path]) -> str:
    """The rows of result files as one Markdown table, with each row's median, range, peak memory and the
    qualifications its samples carry (what the clock covered, emulation)."""
    lines = [
        "| file | workload | implementation | index | mode | backend | threads | blocks | median s | min s | max s "
        "| series/s | cell-months/s | peak RSS MiB | water balance s | recursion s | notes |",
        "|" + "---|" * 17,
    ]
    for path in paths:
        # audited: every report path came through path_arg
        record = json.loads(path.read_text())  # NOSONAR (S8707)
        if record.get("complete") is False:
            raise SystemExit(f"{path}: incomplete benchmark checkpoint; only complete results can be reported")
        for row in record["rows"]:
            cells = [path.stem.removeprefix("palmer_performance_")]
            cells += [
                str(row.get(key, ""))
                for key in ("workload", "implementation", "index", "mode", "backend", "threads", "blocks")
            ]
            notes = {s[key]: None for s in row["samples"] for key in ("stages", "emulation") if key in s}
            cells += [*_measured_cells(row), "; ".join(notes)]
            escaped = [" ".join(cell.splitlines()).replace("|", r"\|") for cell in cells]
            lines.append("| " + " | ".join(escaped) + " |")
    return "\n".join(lines)


@contextmanager
def locked(work: Path) -> Iterator[None]:
    """Hold ``work`` for one run: two runs sharing it would overwrite each other's scratch outputs."""
    import fcntl

    with (work / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{work} is in use by another benchmark run") from None
        yield


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["_child"]:
        spec = json.loads(argv[1])
        print(MARK + json.dumps(CHILDREN[spec["child"]](spec)))
        return 0
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("library", "grid", "comparators"):
        command = sub.add_parser(name)
        command.add_argument("--work", type=path_arg, required=True, help="scratch directory for inputs and outputs")
        command.add_argument("--repeat", type=int, default=MIN_REPETITIONS)
        command.add_argument("--out", type=path_arg)
        if name == "grid":
            command.add_argument("--prcp", type=path_arg, required=True)
            command.add_argument("--tavg", type=path_arg, required=True)
            command.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))
        if name == "comparators":
            command.add_argument("--recipes", type=path_arg, required=True)
    sub.add_parser("report").add_argument("paths", type=path_arg, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "report":
        print(report(args.paths))
        return 0
    args.work.mkdir(parents=True, exist_ok=True)
    with locked(args.work):
        return benchmark(args)


def benchmark(args: argparse.Namespace) -> int:
    """One ``library``, ``grid`` or ``comparators`` run in a work directory this process holds."""
    if args.out and args.out.exists():
        raise SystemExit(f"{args.out} exists; results are never overwritten")
    if args.repeat < MIN_REPETITIONS:
        raise SystemExit(f"--repeat must be at least {MIN_REPETITIONS}")
    record: dict[str, Any] = {
        "ticket": "REFIMPL-35, issue 1637",
        "command": args.command,
        "started": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "revision": revision(),
        "hardware": hardware(),
        "repetitions": args.repeat,
        "equivalence": f"rtol = atol = {RTOL}; full grid: byte identity with each row's reference_sha256",
    }
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or RESULTS / f"palmer_performance_{args.command}_{stamp}.json"
    checkpoint = args.work / f"checkpoint_{args.command}_{stamp}_{os.getpid()}.json"
    with tempfile.TemporaryDirectory(prefix=".palmer-", dir=args.work) as scratch:
        work = Path(scratch)
        if args.command == "library":
            jobs = library_jobs(work)
        elif args.command == "grid":
            record["inputs"] = prepare_grid(args.work, work, args.prcp, args.tavg)
            jobs = grid_jobs(work, record["inputs"]["months"], record["inputs"]["land_cells"], args.workloads)
        else:
            record["recipes"] = recipe_records(args.recipes)
            jobs = comparator_jobs(work, args.recipes)
        run_and_publish(record, jobs, args.repeat, checkpoint, out)
    print(f"wrote {out}")
    failed = [row for row in record["rows"] if row["equivalence_passed"] is False]
    if failed:
        print(f"{len(failed)} rows failed equivalence", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
