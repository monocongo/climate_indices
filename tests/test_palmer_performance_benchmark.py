"""Offline checks for the measurement rules of the Palmer performance benchmark (REFIMPL-35)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from climate_indices.drought import palmer


@pytest.fixture
def bench(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "palmer_performance.py"
    spec = importlib.util.spec_from_file_location("palmer_performance_test", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _sample(wall, rss=1000, unit="KiB"):
    return {"wall_s": wall, "ru_maxrss_raw": rss, "ru_maxrss_unit": unit}


def test_summary_reports_median_min_max_and_throughput(bench):
    summary = bench.summarize([_sample(4.0, 1), _sample(1.0, 3), _sample(2.0, 2)], n_series=10, n_months=12)

    assert summary["median_s"] == 2.0
    assert summary["min_s"] == 1.0
    assert summary["max_s"] == 4.0
    assert summary["series_per_s"] == 5.0
    assert summary["cell_months_per_s"] == 60.0
    assert summary["peak_rss_bytes_max"] == 3 * 1024


def test_summary_refuses_fewer_than_three_repetitions(bench):
    with pytest.raises(ValueError, match="at least 3"):
        bench.summarize([_sample(1.0), _sample(2.0)], n_series=1, n_months=12)


@pytest.mark.parametrize(("unit", "expected"), [("bytes", 100), ("KiB", 102400)])
def test_peak_rss_converts_the_platform_unit(bench, unit, expected):
    assert bench.rss_bytes(100, unit) == expected


@pytest.mark.parametrize(
    "candidate",
    [
        np.array([1.0, -2.0 + 1e-6, np.nan]),  # beyond rtol = atol = 1e-10
        np.array([1.0, -2.0, 0.0]),  # NaN position differs
        np.array([1.0, -2.0]),  # shape differs
    ],
)
def test_equivalence_gate_rejects_a_different_output(bench, candidate):
    assert not bench.equivalent(np.array([1.0, -2.0, np.nan]), candidate)


def test_equivalence_gate_rejects_a_sign_flip_inside_the_tolerance(bench):
    assert not bench.equivalent(np.array([1e-12]), np.array([-1e-12]))


def test_equivalence_gate_accepts_a_difference_inside_the_tolerance(bench):
    assert bench.equivalent(np.array([1.0, -2.0, np.nan]), np.array([1.0 + 1e-12, -2.0, np.nan]))


def test_a_row_that_fails_equivalence_reports_no_timing(bench):
    row = bench.finish_row({"name": "x"}, [_sample(1.0)] * 3, [True, False, True], n_series=1, n_months=12)

    assert row["equivalence_passed"] is False
    assert row["summary"] is None


def test_cell_digest_does_not_depend_on_the_block_partition(bench):
    block = np.arange(60, dtype=np.float64).reshape(3, 20, 1)
    block[0, 0, 0] = np.nan
    outputs = (block, -block)
    split = [tuple(a[:, index] for a in outputs) for index in np.array_split(np.arange(20), 3)]

    assert bench.cell_digest([outputs]) == bench.cell_digest(split)
    assert bench.cell_digest([outputs]) != bench.cell_digest([(block, block)])


def test_a_cell_that_cannot_be_calibrated_stays_nan_beside_a_computed_one(bench):
    fixture = Path(__file__).resolve().parent / "fixture" / "palmer" / "0101"
    precip = np.load(fixture / "precips.npy").astype(np.float64)
    pet = np.load(fixture / "pet.npy").astype(np.float64)
    years = (1895, 1931, 1990)
    block = np.stack([precip, np.full_like(precip, np.nan)], axis=1)[:, :, None]

    outputs = bench._scpdsi_cells(block, np.stack([pet, pet], axis=1)[:, :, None], years)

    expected = palmer.scpdsi(precip, pet, bench.GRID_AWC_INCHES, *years)
    np.testing.assert_array_equal(outputs[0][:, 0, 0], expected[0])  # same call, so bit for bit
    assert np.isnan(outputs[0][:, 1, 0]).all()
