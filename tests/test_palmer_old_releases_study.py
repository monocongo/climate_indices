"""Offline tests of the study of earlier Palmer releases (issue 2047): no release is installed or run."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
STUDY = ROOT / "intercomparison/studies/palmer-old-releases"
PREREG = (ROOT / "docs/research/reference-papers/palmer-old-releases-prereg.md").read_text(encoding="utf-8")


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


study = _load("palmer_old_releases_study", STUDY / "study.py")
worker = study.worker


@pytest.mark.parametrize(
    ("value", "code"),
    [
        (-4.0, -5), (-3.0, -4), (-2.0, -3), (-1.0, -2), (-0.5, -1), (0.0, 0),
        (0.5, 1), (1.0, 2), (2.0, 3), (3.0, 4), (4.0, 5),
    ],
)  # fmt: skip
def test_a_value_on_an_edge_is_in_the_class_farther_from_zero(value, code) -> None:
    assert study.classify(np.array([value])) == code
    if value:
        assert study.classify(np.array([np.nextafter(value, 0.0)])) == code - np.sign(code)


def test_measures_on_known_differences() -> None:
    reference = np.array([[-1.9, -2.0, 0.0, 1.0], [0.0, 0.0, 0.0, np.nan]])
    earlier = np.array([[-2.0, -1.9, 0.05, 3.0], [0.0, 0.0, 0.0, 0.0]])
    result = study.compare("pdsi", earlier, reference, ["0101", "0102"])

    assert result["months_compared"] == 7
    assert result["months_finite_in_one_only"] == 1
    assert result["over_0.05"]["months"] == 3  # 0.05 itself is not above the limit
    assert result["over_1"]["months"] == 1
    assert result["over_1"]["divisions"] == 1
    assert result["largest"] == {"absolute_difference": 2.0, "division": "0101", "month": "1895-04"}
    assert result["at_or_below_minus_2"] == {"enter": 1, "leave": 1}
    assert result["mae"]["median"] == pytest.approx((2.25 / 4 + 0) / 2)
    assert result["same_category"]["share"] == pytest.approx(4 / 7)


def test_the_z_index_has_no_category_share() -> None:
    zeros = np.zeros((2, 24))
    assert study.compare("zindex", zeros, zeros, ["a", "b"])["same_category"] == "not applicable"


def test_alignment_accepts_lag_zero_and_refuses_a_shifted_series() -> None:
    z = np.random.default_rng(0).normal(size=(3, 240))
    assert study.alignment(z, z + 1e-9)["aligned"]
    assert study.alignment(np.roll(z, 12, axis=1), z)["failed"] == 3


def test_expected_loss_coefficient_months_are_those_of_the_protocol() -> None:
    _, _, pet, _ = study.load_inputs()
    months = study.loss_coefficient_months(pet)
    assert (int(months.sum()), int(months.any(axis=1).sum())) == (74, 49)
    assert int(months[:, : study.MAIN].sum()) == 74
    assert "74 known months of 49 divisions" in PREREG


def _synthetic_runs(pet: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    reference = {i: np.random.default_rng(k).normal(size=pet.shape) for k, i in enumerate(study.INDEXES)}
    runs = {name: {i: v.copy() for i, v in reference.items()} for name in worker.RUNS}
    for name in ("R1", "Ref-2021"):
        for values in runs[name].values():
            values[:, study.MAIN :] = np.nan
    return runs


def test_expectations_follow_the_runs() -> None:
    divisions, _, pet, _ = study.load_inputs()
    runs = _synthetic_runs(pet)
    verdicts = study.score(runs, divisions, pet)["expectations"]
    assert verdicts == {"E1": True, "E2": True, "E3": False, "E4": True, "E5": False, "E6": False}

    for index, count in (("pdsi", 177), ("phdi", 24), ("pmdi", 858)):
        for name in ("R2", "R3"):
            runs[name][index].reshape(-1)[:count] += 0.01
    runs["R1"]["pdsi"][:, 0] += 0.1
    runs["R1"]["zindex"][study.loss_coefficient_months(pet)] += 0.2
    runs["U-mm"]["pdsi"] *= -3
    assert all(study.score(runs, divisions, pet)["expectations"].values())

    runs["R1"]["zindex"][0, 0] += 0.2
    assert study.score(runs, divisions, pet)["expectations"]["E4"] is False


def test_a_missing_release_is_reported_and_not_judged() -> None:
    divisions, _, pet, _ = study.load_inputs()
    runs = _synthetic_runs(pet)
    del runs["R2"]
    result = study.score(runs, divisions, pet)
    assert result["not_run"] == ["R2"]
    assert result["expectations"]["E1"] is None
    assert result["expectations"]["E3"] is not None


def test_an_earlier_release_is_refused_without_an_annotated_tag(tmp_path) -> None:
    def git(*arguments: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *arguments], cwd=tmp_path, check=True)

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "protocol")
    assert study.guard("3.4.1", tmp_path) is None
    with pytest.raises(SystemExit, match="no such tag"):
        study.guard("1.0.13", tmp_path)
    git("tag", study.TAG)
    with pytest.raises(SystemExit, match="lightweight"):
        study.guard("1.0.13", tmp_path)
    git("tag", "-f", "-a", study.TAG, "-m", "2026-12-31")
    assert study.guard("1.0.13", tmp_path)["tag"] == study.TAG
    (tmp_path / "changed").write_text("x")
    with pytest.raises(SystemExit, match="modified"):
        study.guard("1.0.13", tmp_path)


def test_the_worker_picks_the_standard_indices_and_converts_only_the_unit_run(monkeypatch) -> None:
    def fake(precips, pet, awc, *_years):
        return tuple(np.full(3, v) for v in (99.0, precips[0], pet[0], awc, 4.0))

    monkeypatch.setattr(worker, "import_module", lambda _: type("M", (), {"scpdsi": fake, "pdsi": fake}))
    ones = np.ones(1536)
    assert [v[0] for v in worker.compute("U-mm", ones, ones, 6.0)] == [25.4, 25.4, 6.0, 4.0]
    assert [v[0] for v in worker.compute("U-in", ones, ones, 6.0)] == [1.0, 1.0, 6.0, 4.0]
    assert [v[0] for v in worker.compute("R1", ones, ones, 6.0)] == [99.0, 1.0, 1.0, 6.0]


@pytest.mark.parametrize("release", ["1.0.13", "2.4.0", "3.2.0", "3.4.1"])
def test_each_lock_holds_the_release_and_the_digest_of_the_protocol(release) -> None:
    lock = (STUDY / "locks" / f"{release}.txt").read_text(encoding="utf-8")
    row = re.search(rf"^\| {re.escape(release)} \| ([\d.]+) \| ([\d.]+).*`([0-9a-f]{{64}})`", PREREG, re.MULTILINE)
    assert row is not None
    assert f"climate-indices=={release} " in lock
    assert row[1] == study.PYTHON[release]
    assert f"numpy=={row[2]} " in lock
    assert f"sha256:{row[3]}" in lock
