"""Offline tests of the study of earlier Palmer releases (issue 2047): no release is installed or run."""

from __future__ import annotations

import importlib.util
import json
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
earlier_module = sys.modules.get("study")
sys.modules["study"] = study  # exploratory.py imports it by this name
exploratory = _load("palmer_old_releases_exploratory", STUDY / "exploratory.py")
del sys.modules["study"]
if earlier_module is not None:
    sys.modules["study"] = earlier_module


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
    assert (result["over_0.005"]["months"], result["over_0.005"]["divisions"]) == (4, 1)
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
    assert verdicts == {"E1": True, "E2": True, "E3": False, "E4": False, "E5": False, "E6": False}

    for index, count in (("pdsi", 177), ("phdi", 24), ("pmdi", 856)):
        for name in ("R2", "R3"):
            runs[name][index].reshape(-1)[-count:] += 0.01  # the last months are in 2022, outside the main window
    runs["R1"]["pdsi"][:, 0] += 0.1
    known = np.argwhere(study.loss_coefficient_months(pet))
    runs["R1"]["zindex"][study.loss_coefficient_months(pet)] += 0.2
    # the two smallest differences that the protocol expects, on either side of 0.005
    runs["R1"]["zindex"][tuple(known[-1])] -= 0.2 - 0.0044
    runs["R1"]["zindex"][tuple(known[-2])] -= 0.2 - 0.0081
    runs["U-mm"]["pdsi"] *= -3
    assert all(study.score(runs, divisions, pet)["expectations"].values())

    # absent, reversed, unexpected, and the small one reversed
    for place, change in ((known[0], -0.2), (known[0], -0.4), ((0, 0), 0.2), (known[-1], -0.008)):
        runs["R1"]["zindex"][tuple(place)] += change
        assert study.score(runs, divisions, pet)["expectations"]["E4"] is False
        runs["R1"]["zindex"][tuple(place)] -= change


@pytest.mark.parametrize(
    ("run", "index", "undecided"),
    [
        ("R2", "zindex", {"E1", "E2"}),
        ("R3", "phdi", {"E2", "E3"}),
        ("R3", "pdsi", {"E2", "E3", "E6"}),
        ("U-mm", "pdsi", {"E6"}),
    ],
)
def test_a_missing_value_in_2022_leaves_only_the_verdicts_that_need_it_open(run, index, undecided) -> None:
    divisions, _, pet, _ = study.load_inputs()
    divisions, pet = divisions[:20], pet[:20]
    runs = _synthetic_runs(pet)
    runs[run][index][5, -1] = np.nan
    verdicts = study.score(runs, divisions, pet)["expectations"]
    assert {name for name, verdict in verdicts.items() if verdict is None} == undecided


def test_amendment_1_changes_only_the_python_of_1_0_13() -> None:
    changed = {release for release in study.PYTHON if study.PYTHON[release] != study.AMENDMENT_1[release]}
    assert changed == {"1.0.13"}
    assert study.AMENDMENT_1["1.0.13"] == "3.9"
    assert study.PYTHON["1.0.13"] == "3.10"
    assert "Amendment 1, 2027-01-01: Python 3.9 for release 1.0.13" in PREREG


@pytest.mark.parametrize(
    ("options", "directory", "python", "filename"),
    [([], ".", "3.10", "results.json"), (["--amendment-1"], "amendment-1", "3.9", "results-amendment-1.json")],
)
def test_the_amendment_keeps_its_runs_and_scores_apart(
    tmp_path, monkeypatch, options, directory, python, filename
) -> None:
    calls = []
    monkeypatch.setattr(study, "run", lambda release, work, jobs, versions: calls.append((work, versions[release])))
    monkeypatch.setattr(
        study,
        "write_results",
        lambda work, name, versions, amendment: calls.append((work, name, versions["1.0.13"], amendment)),
    )
    for command in (["run", "1.0.13"], ["score"]):
        monkeypatch.setattr(sys, "argv", ["study.py", "--work", str(tmp_path), *options, *command])
        study.main()
    work = (tmp_path / directory).resolve()
    assert calls == [(work, python), (work, filename, python, study.AMENDMENT_1_RECORD if options else None)]


def test_the_largest_difference_is_never_a_missing_month() -> None:
    result = study.compare("pdsi", np.array([[np.nan, np.nan, 0.0]]), np.array([[0.0, np.nan, 0.0]]), ["0101"])
    assert result["largest"]["month"] == "1895-03"
    assert (result["months_finite_in_one_only"], result["months_finite_in_neither"]) == (1, 1)


def _reference_runs() -> tuple[list[str], dict[str, dict[str, np.ndarray]]]:
    divisions = study.load_inputs()[0]
    stored = {i: np.stack([np.load(study.FIXTURES / d / f"{i}.npy") for d in divisions]) for i in study.INDEXES}
    cut = {i: np.where(np.arange(study.FULL) < study.MAIN, v, np.nan) for i, v in stored.items()}
    return divisions, {"Ref": stored, "Ref-2021": cut}


def test_an_incomplete_or_different_reference_stops_the_study() -> None:
    divisions, runs = _reference_runs()
    assert study.check_reference(runs, divisions) == 0.0

    first = runs["Ref"]["pdsi"][0, 0]
    runs["Ref"]["pdsi"][0, 0] = first + 0.004
    assert study.check_reference(runs, divisions) == pytest.approx(0.004)
    runs["Ref"]["pdsi"][0, 0] = first + 0.006
    with pytest.raises(SystemExit, match="differs"):
        study.check_reference(runs, divisions)
    runs["Ref"]["pdsi"][1] = np.nan  # a failed division must not hide the difference
    with pytest.raises(SystemExit, match="Ref has missing pdsi"):
        study.check_reference(runs, divisions)

    divisions, runs = _reference_runs()
    runs["Ref-2021"]["pmdi"][:] = np.nan
    with pytest.raises(SystemExit, match="Ref-2021 has missing pmdi"):
        study.check_reference(runs, divisions)


@pytest.mark.parametrize(
    "field",
    [
        "run",
        "function",
        "factor_on_precipitation_and_pet",
        "months_of_input",
        "inputs",
        "lock_sha256",
        "worker_sha256",
        "preregistration",
    ],
)
def test_a_run_from_other_files_is_refused(field) -> None:
    inputs, tag = {"a": "1"}, {"tag": study.TAG, "commit": "c"}
    record = {
        "run": "R1",
        "function": "climate_indices.palmer.pdsi",
        "factor_on_precipitation_and_pet": 1.0,
        "months_of_input": 1536,
        "inputs": inputs,
        "lock_sha256": study._sha256(STUDY / "locks/1.0.13.txt"),
        "worker_sha256": study._sha256(STUDY / "worker.py"),
        "preregistration": tag,
    }
    study.check_provenance("R1", record, inputs, tag)
    with pytest.raises(SystemExit, match=f"R1: {field} is not"):
        study.check_provenance("R1", {**record, field: None}, inputs, tag)


def test_each_comparison_uses_the_registered_runs_and_window() -> None:
    assert set(study.PAIRS.values()) == {
        ("R1", "Ref", 1524), ("R2", "Ref", 1524), ("R3", "Ref", 1524), ("R1", "Ref-2021", 1524),
        ("R2", "Ref", 1536), ("R3", "Ref", 1536), ("U-mm", "Ref", 1536), ("U-mm", "U-in", 1536),
    }  # fmt: skip
    for label, (earlier, reference, months) in study.PAIRS.items():
        if earlier != "U-mm":
            assert label.startswith(worker.RUNS[earlier][0])
            assert ("full record" in label) == (months == study.FULL)
            assert ("reference cut" in label) == (reference == "Ref-2021")
        else:
            assert ("in inches" in label) == (reference == "U-in")


def test_the_intervals_use_the_registered_seed_and_rows(monkeypatch) -> None:
    keys: list[tuple[int, int]] = []
    monkeypatch.setattr(study.metrics, "median_interval", lambda _, seed, row: keys.append((seed, row)) or (0, 0))
    zeros = np.zeros((2, 24))
    study.compare("pdsi", zeros, zeros, ["a", "b"])
    assert keys == [(2047, 6)] * 3 + [(2047, 4), (2047, 7)]


def test_a_misaligned_release_stops_the_scoring() -> None:
    divisions, _, pet, _ = study.load_inputs()
    divisions, pet = divisions[:3], pet[:3]
    runs = _synthetic_runs(pet)
    runs["R1"]["zindex"][0, : study.MAIN] = np.roll(runs["R1"]["zindex"][0, : study.MAIN], 12)  # one is enough
    with pytest.raises(SystemExit, match="not aligned"):
        study.score(runs, divisions, pet)


@pytest.mark.parametrize("failed", [1, 3])
def test_a_failed_division_does_not_stop_the_scoring(failed) -> None:
    divisions, _, pet, _ = study.load_inputs()
    divisions, pet = divisions[:3], pet[:3]
    runs = _synthetic_runs(pet)
    for values in runs["R1"].values():
        values[:failed] = np.nan
    result = study.score(runs, divisions, pet)
    completed = 3 - failed
    assert result["alignment"] == {"aligned": True if completed else None, "divisions": completed, "failed": 0}
    assert result["pairs"]["1.0.13, main window"]["pdsi"]["months_compared"] == completed * study.MAIN
    assert result["pairs"]["2.4.0, full record"]["pdsi"]["months_compared"] == 3 * study.FULL
    assert result["expectations"]["E4"] is None
    assert result["expectations"]["E1"] is True


def test_the_share_of_opposite_z_signs_leaves_out_zeros_and_missing_months() -> None:
    divisions, _, pet, _ = study.load_inputs()
    divisions, pet = divisions[:1], pet[:1]
    runs = {name: {i: np.ones_like(pet) for i in study.INDEXES} for name in ("U-mm", "U-in")}
    runs["U-mm"]["zindex"][0, :3] = (-1.0, 0.0, np.nan)
    share = study.score(runs, divisions, pet)["unit_error_opposite_z_sign_share"]
    assert share == pytest.approx(1 / (pet.size - 1))


def _write_run(work: Path, name: str, divisions: list[str], tag: object, lengths: list[int] | None = None) -> None:
    release, out = worker.RUNS[name][0], work / name
    out.mkdir()
    values = np.zeros((len(divisions), study.FULL))
    np.savez(out / "series.npz", divisions=np.array(divisions), **dict.fromkeys(study.INDEXES, values))
    record = {
        "run": name,
        "function": ".".join(worker.RUNS[name][1:3]),
        "factor_on_precipitation_and_pet": worker.RUNS[name][3],
        "months_of_input": worker.RUNS[name][4],
        "inputs": study.input_checksums(divisions),
        "lock_sha256": study._sha256(STUDY / "locks" / f"{release}.txt"),
        "worker_sha256": study._sha256(STUDY / "worker.py"),
        "preregistration": tag,
        "series_sha256": study._sha256(out / "series.npz"),
        "output_lengths": lengths or [1524 if name in ("R1", "Ref-2021") else 1536],
    }
    worker.write_json(out / "provenance.json", record)


def test_runs_of_the_registered_lengths_are_loaded(tmp_path) -> None:
    divisions = study.load_inputs()[0][:2]
    for name in worker.RUNS:
        _write_run(tmp_path, name, divisions, None)
    runs, provenance, unexpected = study.load_runs(tmp_path, divisions)
    assert set(runs) == set(provenance) == set(worker.RUNS)
    assert unexpected == {}
    with pytest.raises(SystemExit, match="divisions differ"):
        study.load_runs(tmp_path, divisions[::-1])
    with (tmp_path / "R2/series.npz").open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(SystemExit, match="R2: series.npz is not the file"):
        study.load_runs(tmp_path, divisions)


@pytest.mark.parametrize(
    ("python", "versions", "filename"),
    [("3.10.20", study.AMENDMENT_1, "results-amendment-1.json"), ("3.9.25", study.PYTHON, "results.json")],
)
def test_runs_of_another_python_are_not_scored(tmp_path, monkeypatch, python, versions, filename) -> None:
    record = {"R1": {"python": python}}
    monkeypatch.setattr(study, "load_runs", lambda work, divisions, tag: ({}, record, {}))
    with pytest.raises(SystemExit, match=f"R1: ran on Python {python}, expected {versions['1.0.13']}$"):
        study.write_results(tmp_path, filename, versions)


def _made_up_runs() -> dict[str, dict[str, np.ndarray]]:
    base = np.random.default_rng(2047).normal(size=(2, study.FULL))
    runs = {name: {index: base.copy() for index in study.INDEXES} for name in worker.RUNS}
    for name in study.EXPECTED_LENGTH:  # the padding of a run without 2022 is not a failure
        for values in runs[name].values():
            values[:, study.MAIN :] = np.nan
    return runs


@pytest.mark.parametrize("failed", [None, "R1", "U-mm"])
def test_the_exploratory_counts_need_complete_runs(failed) -> None:
    runs = _made_up_runs()
    if failed:
        runs[failed]["pdsi"][1] = np.nan
        with pytest.raises(SystemExit, match=f"{failed} has missing pdsi values"):
            exploratory.measure(runs, ["0101", "0102"])
        return
    exploratory.measure(runs, ["0101", "0102"])
    del runs["U-in"]
    with pytest.raises(SystemExit, match="U-in is absent"):
        exploratory.measure(runs, ["0101", "0102"])


def test_the_exploratory_counts_of_two_made_up_divisions() -> None:
    runs = _made_up_runs()
    runs["R1"]["zindex"][0, 100] += 0.5  # a Z change in the first division only
    runs["R1"]["pdsi"][0, [50, 100, 101]] += 1.0
    runs["R1"]["pdsi"][1, [7, 8]] += 0.25
    runs["Ref"]["pdsi"][1, 1520] += 2.0  # the year 2022 changes one month of 2021
    runs["R2"]["pmdi"][1, 1535] += 0.01
    runs["U-mm"]["pdsi"][1, 13] = -30.0
    found = exploratory.measure(runs, ["0101", "0102"])
    end = {
        "months": 1,
        "divisions": 1,
        "first": "2021-09",
        "last": "2021-09",
        "by_year": {"2021": 1},
        "largest": pytest.approx(2.0),
    }
    assert found["provisional_end_over_0.05"] == end
    assert found["1.0.13_z_changes"] == {"months": 1, "divisions": 1}
    assert found["1.0.13_over_0.05"] == {
        "months": 6, "divisions": 2, "first": "1895-08", "last": "2021-09",
        "by_year": {"1895": 2, "1899": 1, "1903": 2, "2021": 1},
    }  # fmt: skip
    assert found["2.4.0_over_0.005"]["pmdi"]["first"] == "2022-12"
    assert found["3.2.0_over_0.005"]["pmdi"]["months"] == 0
    assert found["against_ref_2021_over_0.05"] == {
        "months": 5, "divisions": 2, "divisions_without_a_z_change": 1, "months_without_a_z_change": 2,
        "largest_without_a_z_change": pytest.approx(0.25),
        "months_before_the_first_z_change": 1, "months_from_the_first_z_change": 2,
    }  # fmt: skip
    unit = found["unit_error"]
    assert (unit["largest_absolute_pdsi"]["division"], unit["largest_absolute_pdsi"]["month"]) == ("0102", "1896-02")
    assert unit["divisions_with_absolute_pdsi_over_20"] == ["0102"]
    assert unit["correlation_per_division"]["largest"] == pytest.approx(1.0)
    assert unit["correlation_per_division"]["smallest"] < 0.9


def test_runs_in_each_others_directories_are_refused(tmp_path) -> None:
    divisions = study.load_inputs()[0][:2]
    for name in ("U-mm", "U-in"):
        _write_run(tmp_path, name, divisions, None)
    (tmp_path / "U-mm").rename(tmp_path / "other")
    (tmp_path / "U-in").rename(tmp_path / "U-mm")
    (tmp_path / "other").rename(tmp_path / "U-in")
    with pytest.raises(SystemExit, match="U-mm: run is not that"):
        study.load_runs(tmp_path, divisions)


def test_an_unexpected_length_stops_only_that_release(tmp_path) -> None:
    divisions = study.load_inputs()[0][:2]
    for name in worker.RUNS:
        _write_run(tmp_path, name, divisions, None, [1512] if name == "R1" else None)
    runs, provenance, unexpected = study.load_runs(tmp_path, divisions)
    assert set(runs) == {"R2", "R3", "Ref", "Ref-2021"}  # no run of 1.0.13
    assert "R1" in provenance
    assert unexpected == {"R1": [1512]}


def test_an_unexpected_length_of_the_reference_stops_the_scoring(tmp_path) -> None:
    divisions = study.load_inputs()[0][:2]
    _write_run(tmp_path, "Ref-2021", divisions, None, [1536])
    with pytest.raises(SystemExit, match="Ref-2021: returned"):
        study.load_runs(tmp_path, divisions)


def test_a_division_that_raises_is_recorded_and_not_raised(monkeypatch) -> None:
    def fail(*_arguments: object) -> None:
        raise ValueError("bad division")

    monkeypatch.setattr(worker, "compute", fail)
    zeros = np.zeros(12)
    assert worker.division(("R1", "0101", zeros, zeros, 5.0)) == ("0101", None, "ValueError: bad division")


def test_the_worker_refuses_another_release_or_a_package_from_outside(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(worker.metadata, "version", lambda _: "2.4.0")
    with pytest.raises(SystemExit, match="R1 needs climate-indices 1.0.13; found 2.4.0"):
        worker.main("R1", 1)
    outside = type("M", (), {"__file__": str(tmp_path / "climate_indices/__init__.py")})
    monkeypatch.setattr(worker, "import_module", lambda _: outside)
    with pytest.raises(SystemExit, match="outside this environment"):
        worker.main("R2", 1)


def test_a_failed_installation_is_recorded_and_removes_older_runs(tmp_path, monkeypatch) -> None:
    for name in ("Ref", "Ref-2021"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "provenance.json").write_text("{}")
    monkeypatch.setattr(study.shutil, "which", lambda _: sys.executable)  # not uv, so the first command fails
    with pytest.raises(SystemExit, match="ended with status"):
        study.run("3.4.1", tmp_path, 1)
    assert not (tmp_path / "Ref").exists()
    assert not (tmp_path / "Ref-2021").exists()
    failure = json.loads((tmp_path / "failures/3.4.1.json").read_text())
    assert failure["command"][1] == "venv"
    assert failure["output"]
    assert failure["platform"]


def test_two_commands_cannot_share_a_work_directory(tmp_path) -> None:
    with study.exclusive(tmp_path), pytest.raises(SystemExit, match="another"), study.exclusive(tmp_path):
        pass


def test_missing_and_infinite_values_are_counted_apart() -> None:
    values = np.array([np.nan, np.inf, -np.inf, 1.0])
    assert worker.nonfinite_counts(values) == {"nan": 1, "infinite": 2}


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
    if numba := re.search(r"\(Numba ([\d.]+)\)", row[0]):
        assert f"numba=={numba[1]} " in lock
    assert study.archive_digest(STUDY / "locks" / f"{release}.txt") == row[3]


REPORT = (ROOT / "docs/research/reference-papers/palmer-old-releases.md").read_text(encoding="utf-8")
# the text before each table of section 1 and 2, by the last part of the pair's label
TABLES = {
    "full record": "Counts are months, with divisions in brackets. Full record",
    "main window": "\nMain window, January 1895",
    "reference cut after 2021": "Against 3.4.1 on a record that also ends in December 2021",
}
LABELS = {"pdsi": "PDSI", "phdi": "PHDI", "pmdi": "PMDI", "zindex": "Z-Index"}


def _results(name: str) -> dict:
    return json.loads((STUDY / "results" / name).read_text(encoding="utf-8"))


def test_the_committed_results_are_those_of_the_tag_and_keep_the_registered_failure() -> None:
    registered, amended = _results("results.json"), _results("results-amendment-1.json")
    tag = {"tag": "prereg/2047-1", "commit": "212069dc2e76fc3140d319e0d9741deb0b658c46"}
    assert registered["preregistration"] == amended["preregistration"] == tag
    assert registered["repository"] == tag["commit"]
    assert "amendment" not in registered
    assert amended["amendment"] == study.AMENDMENT_1_RECORD
    assert amended["repository"][:8] in REPORT
    assert not amended["repository"].endswith("+dirty")
    shared = {"E1": True, "E2": True, "E3": True, "E4": True, "E5": False}
    assert registered["expectations"] == {**shared, "E6": None}
    assert amended["expectations"] == {**shared, "E6": True}
    for name in ("U-mm", "U-in"):
        assert len(registered["runs"][name]["errors"]) == 344
        assert amended["runs"][name]["errors"] == {}
        assert registered["runs"][name]["python"].startswith("3.10.")
        assert amended["runs"][name]["python"].startswith("3.9.")
        assert registered["runs"][name]["packages"] == amended["runs"][name]["packages"]
    for label in study.INCH_PAIRS:
        assert registered["pairs"][label] == amended["pairs"][label]
    for name, run in amended["runs"].items():
        for key in ("archive_sha256", "lock_sha256"):
            assert run[key] == registered["runs"][name][key]
        if name not in ("U-mm", "U-in"):  # those failed in the registered run
            assert run["series_sha256"] == registered["runs"][name]["series_sha256"]
    divisions = study.load_inputs()[0]
    assert registered["inputs"] == amended["inputs"] == study.input_checksums(divisions)
    assert amended["runs"]["R1"]["worker_sha256"] == study._sha256(study.WORKER)


@pytest.mark.parametrize("label", study.INCH_PAIRS)
def test_the_report_states_the_registered_counts(label) -> None:
    release, _, window = label.partition(", ")
    assert REPORT.count(TABLES[window]) == 1
    table = REPORT.split(TABLES[window])[1].split("\n\n")[1].splitlines()
    for index, result in _results("results.json")["pairs"][label].items():
        counts = [f"{result[k]['months']:,} ({result[k]['divisions']})" for k in ("over_0.005", "over_0.05", "over_1")]
        largest, place = result["largest"], "below 1e-13"
        if largest["absolute_difference"] >= 1e-13:
            place = f"{largest['absolute_difference']:.2f} ({largest['division']}, {largest['month']})"
        same = result["same_category"]
        share = "n/a" if same == "not applicable" else f"{100 * same['share']:.3f}%"
        assert f"| {release} | {LABELS[index]} | {' | '.join(counts)} | {place} | {share} |" in table


@pytest.mark.parametrize(
    ("label", "name"),
    [
        ("unit error, against the same function in inches", "U-mm against U-in"),
        ("unit error, against 3.4.1", "U-mm against 3.4.1"),
    ],
)
def test_the_report_states_the_unit_error_of_the_amendment(label, name) -> None:
    for index, result in _results("results-amendment-1.json")["pairs"][label].items():
        mae, largest, same = result["mae"], result["largest"], result["same_category"]
        low, high = mae["median_interval_95"]
        share = "n/a" if same == "not applicable" else f"{100 * same['share_per_division']['median']:.1f}%"
        cells = [
            name,
            LABELS[index],
            f"{mae['median']:.2f} [{low:.2f}, {high:.2f}]",
            f"{mae['p5']:.2f} to {mae['p95']:.2f}",
            f"{100 * result['over_1']['share']:.1f}%",
            f"{largest['absolute_difference']:.1f} ({largest['division']}, {largest['month']})",
            share,
        ]
        assert f"| {' | '.join(cells)} |" in REPORT


def test_the_report_states_the_exploratory_counts() -> None:
    found, amended = _results("exploratory.json"), _results("results-amendment-1.json")
    assert found["status"] == "exploratory, not registered"
    assert found["repository"] == amended["repository"]
    for name, run in found["runs"].items():
        assert run["series_sha256"] == amended["runs"][name]["series_sha256"]
    end, cut, unit = found["provisional_end_over_0.05"], found["against_ref_2021_over_0.05"], found["unit_error"]
    assert set(end["by_year"]) == {"2020", "2021"}
    z, largest, spread = found["1.0.13_z_changes"], unit["largest_absolute_pdsi"], unit["correlation_per_division"]
    for release in ("2.4.0", "3.2.0"):
        counts = found[f"{release}_over_0.005"]
        assert [counts[i]["first"] for i in ("pdsi", "pmdi", "phdi")] == ["2021-04", "2021-04", "2021-07"]
        assert {counts[i]["last"] for i in ("pdsi", "pmdi", "phdi")} == {"2022-11"}
    for text in (
        "The first month above 0.005 is April 2021 for the PDSI and PMDI, and July 2021 for the PHDI",
        "The last month is November 2022",
        f"Of those months, {found['1.0.13_over_0.05']['by_year']['2021']} are in 2021",
        f"{end['months']} PDSI months of {end['divisions']} divisions, and by up to {end['largest']:.2f}",
        f"In {z['months']} months of {z['divisions']} divisions the Z-Index of 1.0.13 is higher",
        f"differs in {cut['months']} months of {cut['divisions']} divisions",
        f"Of the {cut['months']} months, {cut['months_from_the_first_z_change']} are in these divisions",
        f"In {cut['divisions_without_a_z_change']} of the {cut['divisions']} divisions above 0.05",
        f"{cut['months_without_a_z_change']} months, by up to {cut['largest_without_a_z_change']:.2f}",
        f"Another {cut['months_before_the_first_z_change']} months come before the first change",
        f"below -20 in {len(unit['divisions_with_absolute_pdsi_over_20'])} divisions",
        f"reaches {largest['millimetres']:,.0f} in absolute value in division {largest['division']}, November 1982",
        f"{spread['median']:.2f} in the median division, and from {spread['smallest']:.2f} to {spread['largest']:.2f}",
        "falls from {inches:,} to {millimetres:,}".format(**unit["months_at_or_below_minus_2"]),
    ):
        assert text in REPORT
    assert largest["month"] == "1982-11"


def test_the_report_states_the_other_scores() -> None:
    registered, amended = _results("results.json"), _results("results-amendment-1.json")
    unit = amended["pairs"]["unit error, against the same function in inches"]["pdsi"]
    low = registered["pairs"]["1.0.13, main window"]["pdsi"]["at_or_below_minus_2"]
    changed = 1 - unit["same_category"]["share_per_division"]["median"]
    assert registered["alignment"] == {"aligned": True, "divisions": 344, "failed": 0}
    assert registered["runs"]["R1"]["output_lengths"] == [1524]
    for text in (
        "The lag check passed in all 344 divisions",
        "returned 1,524 of 1,536 months in every division",
        f"With 1.0.13, {low['enter']} months enter and {low['leave']} leave",
        f"the mean absolute difference is {unit['mae']['median']:.2f} and {100 * changed:.0f}% of the months",
        "{enter:,} months enter and {leave:,} leave, U-mm against U-in".format(**unit["at_or_below_minus_2"]),
        f"opposite in {100 * amended['unit_error_opposite_z_sign_share']:.1f}% of all months",
    ):
        assert text in REPORT
