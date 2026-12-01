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
    assert MANIFEST["protocol_version"] == metrics.PROTOCOL_VERSION
    for case_id, case in CASES.items():
        assert {key: TRUTH_ENTRIES[case_id][key] for key in case} == case
        oracle = TRUTH_ENTRIES[case_id]["oracle"]
        assert oracle["counts"].keys() == set(synthetic.COUNT_KEYS)
        assert [band["lower"] for band in oracle["bands"]] == [0.0, 1.0, 2.0]
        assert oracle["overall"].keys() == {"bias", "rmse", "max_abs_error"}


@pytest.mark.parametrize("family", ["gamma", "pearson3", "lognorm", "fisk", "genextreme"])
def test_each_case_changes_one_factor(family: str) -> None:
    def factors(case: dict) -> dict:
        return {
            "shape": case["shape_label"],
            "p0": case["p0"],
            "n_years": case["n_years"],
            "short_calibration": case["calibration_years"] != [0, case["n_years"]],
            "seasonal": case["seasonal_amplitude"],
        }

    base = CASES[f"{family}-base"]
    changes = []
    for case in (c for c in CASES.values() if c["family"] == family and c is not base):
        (change,) = [(k, v) for k, v in factors(case).items() if v != factors(base)[k]]
        changes.append(change)
        differing = {k for k in base["params"] if case["params"][k] != base["params"][k]}
        assert differing == ({case["shape_name"]} if change[0] == "shape" else set()), case["id"]
    expected = [("shape", "skewed"), ("shape", "near-normal"), ("n_years", 20), ("n_years", 30), ("n_years", 100)]
    expected += [("short_calibration", True), ("seasonal", 0.5)]
    if family in ("gamma", "pearson3", "lognorm"):
        expected += [("p0", 0.1), ("p0", 0.5), ("p0", 0.9)]
    assert sorted(changes, key=str) == sorted(expected, key=str)


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_truth_bytes_reproduce(case_id: str) -> None:
    assert synthetic.case_digest(CASES[case_id], SEED, REPLICATES) == TRUTH_ENTRIES[case_id]["sha256"]


@pytest.mark.parametrize("case_id", sorted(STRESS))
def test_stress_bytes_reproduce(case_id: str) -> None:
    case, entry = STRESS[case_id], STRESS_ENTRIES[case_id]
    assert synthetic.digest(case["x"], case["affected_mask"]) == entry["sha256"]
    # the digest does not cover these: the three calibration cases share one
    metadata = {k: v for k, v in case.items() if k not in ("x", "affected_mask")}
    assert {k: entry[k] for k in metadata} == metadata
    assert (str(case["x"].dtype), case["x"].size) == (entry["dtype"], entry["n"])
    assert case["affected_mask"].shape == case["x"].shape
    assert case["affected_mask"].dtype == bool
    assert 0 < case["affected_mask"].sum() == entry["n_affected"]


def test_replicates_use_the_protocol_stream() -> None:
    case = CASES["gamma-p0-0.5"]
    stream = np.random.SeedSequence([1613, 4, 3])  # protocol: [seed, stream 4, replicate]
    u = np.random.Generator(np.random.PCG64(stream)).random(600).reshape(50, 12)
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


def test_truth_of_the_seasonal_lognormal_has_its_closed_form() -> None:
    one = synthetic.generate(CASES["lognorm-seasonal"], SEED, 0)
    scale = 60.0 * (1.0 + 0.5 * np.sin(2.0 * np.pi * np.arange(12) / 12.0))
    # the z-score of log(x); atol covers the rounding of the truth and ndtri(cdf) in the tails
    np.testing.assert_allclose(one["truth"], np.log(one["x"] / scale) / 0.6, rtol=0, atol=1e-7)


def test_pearson3_has_the_grid_bound_deviation_and_skew() -> None:
    for month in (0, 3):  # seasonal factors 1 and 1.5
        dist = synthetic.distribution(CASES["pearson3-seasonal"], month)
        variance, skew = dist.stats(moments="vs")
        # support() reports (-inf, inf) for pearson3, so the lower bound is read from the CDF
        assert dist.cdf(4.999) == 0.0 < dist.ppf(1e-12) - 5.0
        assert dist.cdf(5.2) > 0.0
        assert math.sqrt(variance) == pytest.approx(40.0 * (1.5 if month else 1.0), rel=1e-12)
        assert skew == pytest.approx(1.0, rel=1e-12)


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


def test_oracle_fits_only_the_calibration_years() -> None:
    case = CASES["gamma-short-calibration"]
    one = synthetic.generate(case, SEED, 0)
    changed = one["x"].copy()
    changed[30:] *= 3.0
    before, _ = synthetic.oracle_index(case, one["x"], one["zero_mask"])
    after, _ = synthetic.oracle_index(case, changed, one["zero_mask"])
    np.testing.assert_array_equal(after[:30], before[:30])
    assert not np.array_equal(after[30:], before[30:])


def test_oracle_takes_p0_from_the_calibration_years() -> None:
    case = {**CASES["gamma-p0-0.5"], "calibration_years": [0, 30]}
    one = synthetic.generate(case, SEED, 0)
    index, _ = synthetic.oracle_index(case, one["x"], one["zero_mask"])
    for month in range(12):
        zeros = one["zero_mask"][:, month]
        np.testing.assert_allclose(index[zeros, month], ndtri(one["zero_mask"][:30, month].mean()), rtol=1e-12)


def test_oracle_fits_from_four_positive_values() -> None:
    case = CASES["gamma-base"]
    x = np.zeros((50, 12))
    x[:3, 0] = (10.0, 20.0, 40.0)
    x[:4, 1] = (10.0, 20.0, 40.0, 80.0)
    index, counts = synthetic.oracle_index(case, x, x == 0.0)
    assert np.isnan(index[:, 0]).all()
    assert np.isfinite(index[:4, 1]).all()
    assert counts["n_months_unfitted"] == 11


def test_oracle_counts_a_fit_that_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("no convergence")

    monkeypatch.setattr(synthetic.stats.gamma, "fit", fail)
    one = synthetic.generate(CASES["gamma-base"], SEED, 0)
    index, counts = synthetic.oracle_index(CASES["gamma-base"], one["x"], one["zero_mask"])
    assert np.isnan(index).all()
    assert counts == {"n_months_unfitted": 0, "n_months_fit_failed": 12, "n_months_irregular": 0}


def test_oracle_counts_irregular_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synthetic.stats.pearson3, "fit", lambda *args, **kwargs: (2.5, 100.0, 40.0))
    case = CASES["pearson3-base"]
    one = synthetic.generate(case, SEED, 0)
    _, counts = synthetic.oracle_index(case, one["x"], one["zero_mask"])
    assert counts["n_months_irregular"] == 12
    assert synthetic.oracle_baseline(case, SEED, 2)["counts"]["n_months_irregular"] == 24


def test_baseline_counts_infinities_at_scored_positions_only(monkeypatch: pytest.MonkeyPatch) -> None:
    case = CASES["gamma-p0-0.5"]
    one = synthetic.generate(case, SEED, 0)
    index = one["truth"].copy()
    index[tuple(np.argwhere(~one["zero_mask"])[0])] = -np.inf
    index[tuple(np.argwhere(one["zero_mask"])[0])] = -np.inf
    fits = {"n_months_unfitted": 0, "n_months_fit_failed": 0, "n_months_irregular": 0}
    monkeypatch.setattr(synthetic, "oracle_index", lambda *args: (index, fits))
    counts = synthetic.oracle_baseline(case, SEED, 1)["counts"]
    assert (counts["n_index_infinite"], counts["n_index_not_finite"]) == (1, 1)


@pytest.mark.parametrize(
    ("family", "shape", "irregular"),
    [
        ("pearson3", 2.0, True),
        ("pearson3", -2.5, True),
        ("pearson3", 1.9, False),
        ("fisk", 0.9, True),
        ("fisk", 1.0, False),
        ("genextreme", 1.1, True),
        ("genextreme", -0.2, False),
        ("gamma", 0.5, False),  # two parameters: no free bound to collapse
    ],
)
def test_irregular_shapes(family: str, shape: float, irregular: bool) -> None:
    assert synthetic._irregular(family, shape) is irregular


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


def test_stress_july_cases_hold_what_they_describe() -> None:
    julys = np.arange(6, 360, 12)
    values = {}
    for name in ("zero-month", "constant-month", "one-nonzero", "too-few-values", "exact-ties"):
        np.testing.assert_array_equal(np.flatnonzero(STRESS[name]["affected_mask"]), julys)
        values[name] = STRESS[name]["x"][julys]
    assert np.all(values["zero-month"] == 0.0)
    assert np.all(values["constant-month"] == 50.0)
    assert values["one-nonzero"][values["one-nonzero"] != 0.0].tolist() == [30.0]
    assert sorted(values["too-few-values"][np.isfinite(values["too-few-values"])]) == [20.0, 60.0]
    assert set(values["exact-ties"]) == {10.0, 20.0, 30.0}


@pytest.mark.parametrize("seed", [SEED, 186])  # 186 draws base values of 400 or more, in July too
def test_stress_water_balance_signs(seed: int) -> None:
    stress = {case["id"]: case for case in synthetic.stress_cases(seed)}
    assert np.all(stress["water-balance-negative"]["x"] < 0.0)
    mixed = stress["water-balance-negative-month"]["x"].reshape(30, 12)
    others = np.delete(mixed, 6, axis=1)
    assert np.all(mixed[:, 6] < 0.0)
    assert others.min() < 0.0 < others.max()


def test_stress_outliers_follow_the_calibration_period() -> None:
    for name in ("above-calibration", "below-calibration"):
        case = STRESS[name]
        (spike,) = np.flatnonzero(case["affected_mask"])
        assert case["calibration"] == [1951, 1970]
        assert (1951 + spike // 12, spike % 12) == (1976, 6)
    above = STRESS["above-calibration"]["x"]
    assert above[306] >= 10.0 * np.delete(above, 306).max()
    assert STRESS["below-calibration"]["x"][306] == 1e-6


def test_stress_whole_record_cases() -> None:
    calibrations = {
        "calibration-outside": [1901, 1930],
        "calibration-overlaps-start": [1941, 1960],
        "calibration-short": [1961, 1970],
    }
    for name, calibration in calibrations.items():
        assert STRESS[name]["calibration"] == calibration
    whole = (*calibrations, "water-balance-negative", "magnitude-large", "magnitude-small", "float32")
    for name in whole:
        assert STRESS[name]["affected_mask"].all(), name
    np.testing.assert_allclose(STRESS["magnitude-large"]["x"], 1e24 * STRESS["magnitude-small"]["x"], rtol=1e-12)
    assert STRESS["float32"]["x"].dtype == np.float32
    assert [STRESS[n]["scale"] for n in ("gap-interior", "daily-leap-days", "float32")] == [3, 30, 1]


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
    for case in synthetic.expand_cases(grid):
        x, truth, zero_mask = (
            np.load(tmp_path / "truth" / f"{case['id']}-{name}.npy") for name in ("x", "truth", "zero_mask")
        )
        written = synthetic.digest(*(array[k] for k in range(2) for array in (x, truth)))
        assert written == synthetic.case_digest(case, SEED, 2), case["id"]
        np.testing.assert_array_equal(zero_mask, [synthetic.generate(case, SEED, k)["zero_mask"] for k in range(2)])
    for case_id, entry in STRESS_ENTRIES.items():
        x, mask = (np.load(tmp_path / "stress" / f"{case_id}-{name}.npy") for name in ("x", "affected_mask"))
        assert (str(x.dtype), synthetic.digest(x, mask)) == (entry["dtype"], entry["sha256"]), case_id


@pytest.mark.parametrize("count", [0, synthetic.MAX_REPLICATES + 1, 2.0, "2", True])
def test_a_replicate_count_out_of_range_raises(count: object, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="replicates must be"):
        synthetic.write_arrays({**GRID, "replicates": count}, tmp_path)


def test_t0_provenance() -> None:
    record = json.loads((synthetic.T0_DIR / "provenance.json").read_text())
    jsonschema.validate(record, json.loads((ROOT / "tests/fixture/provenance_schema.json").read_text()))
    assert record["checksum_sha256"] == hashlib.sha256(synthetic.GRID_PATH.read_bytes()).hexdigest()
