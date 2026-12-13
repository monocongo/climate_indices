"""Performance benchmarks for the flood family (RUST-016).

Compares each Rust-backed flood index with the Python implementation it replaces
and times the ``flood_events`` scan:

- effective precipitation, EDI, the Flood Index, and the Antecedent
  Precipitation Index, each run once through the Rust kernels and once with the
  extension switched off, on the same synthetic gridded record;
- a guard that fails when a Rust path is more than a quarter slower than the Python path it replaces;
- the ``flood_events`` scan, which is NumPy only.

Timed tests are marked with @pytest.mark.benchmark and excluded from default test
runs. Run them explicitly with: pytest -m benchmark --benchmark-enable

Scale is configured through environment variables, all parsed as comma-separated
integers (CI-friendly defaults in parentheses):

- BENCHMARK_FLOOD_GRID_SIDES (8,16,32): grid sides for the throughput benchmarks
- BENCHMARK_FLOOD_RECORD_YEARS (5): record length in years, at 366 days per year
  (the all-leap layout EDI and the Flood Index read); at least three
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from functools import partial
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from climate_indices import flood
from climate_indices.flood import _native as flood_native
from tests import conftest


def _env_ints(name: str, default: str) -> tuple[int, ...]:
    """Read a comma-separated integer list from the environment."""
    raw = os.getenv(name, default)
    values = tuple(int(part) for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError(f"{name} must hold at least one integer, got {raw!r}")
    return values


# grid sides exercised by the throughput benchmarks
_GRID_SIDES = _env_ints("BENCHMARK_FLOOD_GRID_SIDES", "8,16,32")

# record length in years for the throughput benchmarks; EDI and the Flood Index
# need a warm-up year plus two calibration years
_RECORD_YEARS = max(_env_ints("BENCHMARK_FLOOD_RECORD_YEARS", "5")[0], 3)

# days per year in the all-leap layout EDI and the Flood Index read
_DAYS_PER_YEAR = 366

# first calendar year of every synthetic record
_START_YEAR = 2000

# fixed scale for the deterministic guard: large enough that one call is well
# above timer noise, small enough for every CI runner
_GUARD_GRID_SIDE = 16

# timing repetitions per path (best-of, which filters CI noise)
_REPEATS = 5

# decay constant for the Antecedent Precipitation Index benchmarks
_API_DECAY = 0.9


def _rain(years: int, side: int, seed: int = 0) -> np.ndarray:
    """Showery daily rain on a square grid in the all-leap layout: about half the days dry."""
    rng = np.random.default_rng(seed)
    shape = (years * _DAYS_PER_YEAR, side, side)
    return rng.gamma(0.5, 8.0, shape) * (rng.random(shape) < 0.5)


def _pe(years: int, side: int) -> np.ndarray:
    """Effective precipitation of the synthetic record, the input EDI and the Flood Index read."""
    with np.errstate(all="ignore"):
        return flood.effective_precipitation(_rain(years, side))


@pytest.fixture(scope="module")
def native() -> ModuleType:
    """The built Rust extension; skips these tests when it is absent (required in the native CI legs)."""
    return conftest.import_native()


def _measure(run: Callable[[], Any]) -> float:
    """Return one wall-clock timing of ``run``, in seconds."""
    start = time.perf_counter()
    run()
    return time.perf_counter() - start


def _time_both_paths(
    monkeypatch: pytest.MonkeyPatch, native: ModuleType, run: Callable[[], Any]
) -> tuple[float, float]:
    """Return ``run``'s best seconds through the Rust kernels and on the Python path."""
    recorder = conftest.NativeRecorder(native)
    rust = python = float("inf")
    with conftest.native_errstate():
        # one untimed run per path excludes first-call allocation costs
        monkeypatch.setattr(flood_native, "_native", recorder)
        run()
        # a declined dispatch would time the Python path against itself
        assert recorder.calls, "no Rust kernel ran"
        monkeypatch.setattr(flood_native, "_native", None)
        run()
        for _ in range(_REPEATS):
            # alternate, so a slow spell on a shared runner reaches both paths
            monkeypatch.setattr(flood_native, "_native", native)
            rust = min(rust, _measure(run))
            monkeypatch.setattr(flood_native, "_native", None)
            python = min(python, _measure(run))
    return rust, python


def _pe_run(years: int, side: int) -> Callable[[], Any]:
    return partial(flood.effective_precipitation, _rain(years, side))


def _edi_run(years: int, side: int) -> Callable[[], Any]:
    return partial(flood.edi, _pe(years, side), _START_YEAR, _START_YEAR + 1, _START_YEAR + years - 1)


def _flood_index_run(years: int, side: int) -> Callable[[], Any]:
    return partial(
        flood.flood_index,
        _pe(years, side),
        _START_YEAR,
        _START_YEAR + 1,
        _START_YEAR + years - 1,
        year_start_month=1,
    )


def _api_run(years: int, side: int) -> Callable[[], Any]:
    return partial(flood.antecedent_precipitation_index, _rain(years, side), _API_DECAY)


@pytest.mark.benchmark
@pytest.mark.parametrize("side", _GRID_SIDES)
def test_effective_precipitation_rust_against_python(benchmark, monkeypatch, native, side: int) -> None:
    """Time effective precipitation on the Rust kernel and the Python path."""
    run = _pe_run(_RECORD_YEARS, side)
    rust, python = _time_both_paths(monkeypatch, native, run)
    benchmark.extra_info.update(python_seconds=python, rust_seconds=rust, speedup=python / rust)
    monkeypatch.setattr(flood_native, "_native", native)
    with np.errstate(all="ignore"):
        benchmark(run)


@pytest.mark.benchmark
@pytest.mark.parametrize("side", _GRID_SIDES)
def test_edi_rust_against_python(benchmark, monkeypatch, native, side: int) -> None:
    """Time the EDI on the Rust kernel and the Python path."""
    run = _edi_run(_RECORD_YEARS, side)
    rust, python = _time_both_paths(monkeypatch, native, run)
    benchmark.extra_info.update(python_seconds=python, rust_seconds=rust, speedup=python / rust)
    monkeypatch.setattr(flood_native, "_native", native)
    with np.errstate(all="ignore"):
        benchmark(run)


@pytest.mark.benchmark
@pytest.mark.parametrize("side", _GRID_SIDES)
def test_flood_index_rust_against_python(benchmark, monkeypatch, native, side: int) -> None:
    """Time the Flood Index on the Rust kernel and the Python path."""
    run = _flood_index_run(_RECORD_YEARS, side)
    rust, python = _time_both_paths(monkeypatch, native, run)
    benchmark.extra_info.update(python_seconds=python, rust_seconds=rust, speedup=python / rust)
    monkeypatch.setattr(flood_native, "_native", native)
    with np.errstate(all="ignore"):
        benchmark(run)


@pytest.mark.benchmark
@pytest.mark.parametrize("side", _GRID_SIDES)
def test_antecedent_precipitation_index_rust_against_python(benchmark, monkeypatch, native, side: int) -> None:
    """Time the API on the Rust kernel and the Python path."""
    run = _api_run(_RECORD_YEARS, side)
    rust, python = _time_both_paths(monkeypatch, native, run)
    benchmark.extra_info.update(python_seconds=python, rust_seconds=rust, speedup=python / rust)
    monkeypatch.setattr(flood_native, "_native", native)
    with np.errstate(all="ignore"):
        benchmark(run)


# Ratio budget for the Rust-versus-Python guard: the permitted Rust/Python time
# ratio, not a measured one. The EDI kernel is near parity with Python (1.02 to
# 1.09 times faster at the guard size on ubuntu-latest), so a ratio of 1.0 leaves
# no room for runner variance. 1.25 still fails a Rust path more than a quarter
# slower than the code it replaces.
_RUST_RATIO_BUDGET = 1.25


def _within_budget(rust_seconds: float, python_seconds: float, budget: float = _RUST_RATIO_BUDGET) -> bool:
    """Whether a Rust path costs at most ``budget`` times the Python path it replaces."""
    return rust_seconds <= python_seconds * budget


@pytest.mark.benchmark
@pytest.mark.parametrize(
    "make_run",
    [_pe_run, _edi_run, _flood_index_run, _api_run],
    ids=["effective_precipitation", "edi", "flood_index", "antecedent_precipitation_index"],
)
def test_rust_path_is_not_slower_than_python(monkeypatch, native, make_run) -> None:
    rust, python = _time_both_paths(monkeypatch, native, make_run(_RECORD_YEARS, _GUARD_GRID_SIDE))
    assert _within_budget(rust, python), f"Rust {rust:.4f}s against Python {python:.4f}s"


def test_budget_policy_accepts_a_faster_and_rejects_a_slower_rust_path() -> None:
    """The guard's failure path, without depending on wall-clock measurements."""
    assert _within_budget(0.5, 1.0)
    assert _within_budget(1.0, 1.0)
    assert _within_budget(1.25, 1.0)
    assert not _within_budget(1.5, 1.0)
    assert _within_budget(1.5, 1.0, budget=2.0)


def test_timing_refuses_a_run_that_reaches_no_rust_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    """An extension that declines the dispatch must fail the timing, not time Python against itself."""
    no_kernels = ModuleType("no_kernels")
    run = _api_run(years=3, side=2)
    with pytest.raises(AssertionError, match="no Rust kernel ran"):
        _time_both_paths(monkeypatch=monkeypatch, native=no_kernels, run=run)


@pytest.mark.benchmark
@pytest.mark.parametrize("side", [8, 32])
def test_flood_events_scan_throughput(benchmark, side: int) -> None:
    rng = np.random.default_rng(0)
    index = rng.normal(size=(3650, side, side))
    events = benchmark(flood.flood_events, index, min_duration=2)
    assert len(events) > 0
