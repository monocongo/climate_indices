"""Tests of the T0 synthetic generator (REFIMPL-11, issue 1613).

The digest tests are the two-platform reproducibility check: CI runs them on Linux and macOS
against the same committed manifest. The oracle numbers come from an optimizer and are not
reproducible bit for bit, so only one case is recomputed, with a tolerance.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType

import jsonschema
import numpy as np
import pytest
from scipy.special import ndtri

ROOT = Path(__file__).parent.parent
HARNESS = ROOT / "intercomparison"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


synthetic = _load("intercomparison_synthetic", HARNESS / "synthetic.py")
metrics = synthetic.metrics

GRID = synthetic.load_grid()
SEED, REPLICATES = GRID["seed"], GRID["replicates"]
CASES = {case["id"]: case for case in synthetic.expand_cases(GRID)}
STRESS = {case["id"]: case for case in synthetic.stress_cases(SEED)}
MANIFEST = json.loads(synthetic.MANIFEST_PATH.read_text())
TRUTH_ENTRIES = {entry["id"]: entry for entry in MANIFEST["truth_cases"]}
STRESS_ENTRIES = {entry["id"]: entry for entry in MANIFEST["stress_cases"]}


def test_manifest_matches_the_grid() -> None:
    # A tripwire: adding or dropping a case is a dated amendment in inputs.md.
    assert len(CASES) == 49
    assert len(STRESS) == 19
    assert TRUTH_ENTRIES.keys() == CASES.keys()
    assert STRESS_ENTRIES.keys() == STRESS.keys()
    assert (MANIFEST["seed"], MANIFEST["replicates"]) == (SEED, REPLICATES)
    for case_id, case in CASES.items():
        assert {key: TRUTH_ENTRIES[case_id][key] for key in case} == case


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_truth_bytes_reproduce(case_id: str) -> None:
    assert synthetic.case_digest(CASES[case_id], SEED, REPLICATES) == TRUTH_ENTRIES[case_id]["sha256"]


@pytest.mark.parametrize("case_id", sorted(STRESS))
def test_stress_bytes_reproduce(case_id: str) -> None:
    case, entry = STRESS[case_id], STRESS_ENTRIES[case_id]
    assert synthetic.digest(case["x"], case["affected_mask"]) == entry["sha256"]
    assert (str(case["x"].dtype), case["x"].size) == (entry["dtype"], entry["n"])
    assert case["affected_mask"].shape == case["x"].shape
    assert case["affected_mask"].dtype == bool
    assert 0 < case["affected_mask"].sum() == entry["n_affected"]


def test_replicates_use_the_protocol_stream() -> None:
    case = CASES["gamma-p0-0.5"]
    u = metrics.rng(SEED, metrics.STREAM_SYNTHETIC, 3).random(600).reshape(50, 12)
    one = synthetic.generate(case, SEED, 3)
    np.testing.assert_array_equal(one["zero_mask"], u < 0.5)
    np.testing.assert_array_equal(one["x"] == 0.0, u < 0.5)
    assert not np.array_equal(one["x"], synthetic.generate(case, SEED, 4)["x"])


@pytest.mark.parametrize(
    "case_id", ["gamma-base", "pearson3-p0-0.5", "lognorm-seasonal", "fisk-base", "genextreme-base"]
)
def test_truth_is_the_normal_quantile_of_the_mixed_distribution(case_id: str) -> None:
    case = CASES[case_id]
    one = synthetic.generate(case, SEED, 0)
    u = metrics.rng(SEED, metrics.STREAM_SYNTHETIC, 0).random(one["x"].size).reshape(one["x"].shape)
    positive = ~one["zero_mask"]
    p0 = case["p0"]
    for month in range(12):
        keep = positive[:, month]
        cdf = synthetic.distribution(case, month).cdf(one["x"][keep, month])
        np.testing.assert_allclose(one["truth"][keep, month], ndtri(p0 + (1 - p0) * cdf), rtol=0, atol=1e-8)
    # x is the quantile of u, so F(x) returns u up to the rounding of x
    np.testing.assert_allclose(one["truth"][positive], ndtri(u[positive]), rtol=0, atol=1e-4)
    np.testing.assert_allclose(one["truth"][~positive], ndtri(p0), rtol=0, atol=1e-8)
    np.testing.assert_array_equal(one["x"], np.round(one["x"], synthetic.X_DECIMALS))
    for month in range(12):
        keep = positive[:, month]
        order = np.argsort(one["x"][keep, month])
        assert np.all(np.diff(one["truth"][keep, month][order]) > 0)


def test_the_truth_of_a_sample_is_standard_normal() -> None:
    truth = np.concatenate(
        [synthetic.generate(CASES["gamma-base"], SEED, k)["truth"].ravel() for k in range(REPLICATES)]
    )
    # 60000 independent draws: the standard errors are about 0.004 (mean) and 0.003 (sd)
    assert abs(truth.mean()) < 0.02
    assert abs(truth.std() - 1.0) < 0.02


@pytest.mark.parametrize("p0", [0.1, 0.5, 0.9])
def test_zero_share_is_p0(p0: float) -> None:
    case = CASES[f"gamma-p0-{p0}"]
    share = np.mean([synthetic.generate(case, SEED, k)["zero_mask"].mean() for k in range(REPLICATES)])
    assert share == pytest.approx(p0, abs=0.01)


def test_nonnegative_domain_stays_nonnegative() -> None:
    for case in CASES.values():
        x = synthetic.generate(case, SEED, 0)["x"]
        if case["domain"] == "precipitation":
            assert x.min() >= 0.0, case["id"]
        else:
            assert x.min() < 0.0 < x.max(), case["id"]


def test_a_positive_value_that_rounds_to_zero_raises() -> None:
    case = {**CASES["gamma-base"], "params": {"a": 2.0, "scale": 1e-9}}
    with pytest.raises(ValueError, match="rounds to zero"):
        synthetic.generate(case, SEED, 0)


def test_shorter_record_is_a_prefix() -> None:
    long = synthetic.generate(CASES["gamma-years-100"], SEED, 0)["x"]
    np.testing.assert_array_equal(long[:20], synthetic.generate(CASES["gamma-years-20"], SEED, 0)["x"])


def test_oracle_baseline_matches_the_manifest() -> None:
    got = synthetic.oracle_baseline(CASES["gamma-base"], SEED, REPLICATES)
    want = TRUTH_ENTRIES["gamma-base"]["oracle"]
    assert got["counts"] == want["counts"]
    for name in ("bias", "rmse", "max_abs_error"):
        assert got["overall"][name]["median"] == pytest.approx(want["overall"][name]["median"], abs=1e-3)
    # sampling error only: near-unbiased, and RMSE near that of 50 values per calendar month
    assert abs(got["overall"]["bias"]["median"]) < 0.05
    assert 0.1 < got["overall"]["rmse"]["median"] < 0.25


def test_oracle_reaches_a_maximum_for_the_shifted_log_logistic() -> None:
    """SciPy's default start fails here, with an overall bias near 0.8."""
    case = CASES["fisk-base"]
    one = synthetic.generate(case, SEED, 0)
    index, _ = synthetic.oracle_index(case, one["x"], one["zero_mask"])
    assert abs(np.mean(index - one["truth"])) < 0.15


def test_oracle_leaves_unfittable_months_nan() -> None:
    case = CASES["gamma-base"]
    x = np.zeros((50, 12))
    x[: synthetic.MIN_POSITIVE - 1] = 10.0
    assert np.isnan(synthetic.oracle_index(case, x, x == 0.0)[0]).all()


def test_rounded_baseline_maps_nan_to_null() -> None:
    assert synthetic._rounded(math.nan) is None
    assert synthetic._rounded(0.123456789) == 0.123457
    assert synthetic._rounded(100) == 100


def test_stress_gap_masks_cover_the_windows_that_hold_the_gap() -> None:
    for case_id in ("gap-interior", "gap-record-start", "gap-record-end"):
        case = STRESS[case_id]
        (gap,) = np.flatnonzero(np.isnan(case["x"]))
        windows = [i for i in range(case["x"].size) if i - case["scale"] < gap <= i]
        np.testing.assert_array_equal(np.flatnonzero(case["affected_mask"]), windows)


def test_stress_leap_days() -> None:
    case = STRESS["daily-leap-days"]
    dates = np.datetime64(case["start"]) + np.arange(case["x"].size)
    leap_days = np.flatnonzero([str(d)[5:] == "02-29" for d in dates])
    assert leap_days.size == 8  # 1952 to 1980
    windows = [i for day in leap_days for i in range(day, day + case["scale"])]
    np.testing.assert_array_equal(np.flatnonzero(case["affected_mask"]), windows)


def test_write_produces_the_hashed_arrays(tmp_path: Path) -> None:
    grid = {**GRID, "replicates": 2, "families": {"gamma": GRID["families"]["gamma"]}}
    synthetic.write_arrays(grid, tmp_path)
    x = np.load(tmp_path / "truth" / "gamma-base-x.npy")
    np.testing.assert_array_equal(x[1], synthetic.generate(CASES["gamma-base"], SEED, 1)["x"])
    mask = np.load(tmp_path / "stress" / "float32-affected_mask.npy")
    np.testing.assert_array_equal(mask, STRESS["float32"]["affected_mask"])


def test_t0_provenance() -> None:
    record = json.loads((synthetic.T0_DIR / "provenance.json").read_text())
    jsonschema.validate(record, json.loads((ROOT / "tests/fixture/provenance_schema.json").read_text()))
    assert record["checksum_sha256"] == hashlib.sha256(synthetic.GRID_PATH.read_bytes()).hexdigest()
