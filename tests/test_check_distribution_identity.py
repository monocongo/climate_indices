"""Tests for the before/after identity check of the distribution families (#1832)."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from scripts import check_distribution_identity as identity


def _digest(value: object) -> str:
    sha = hashlib.sha256()
    identity._digest(value, sha.update)
    return sha.hexdigest()


def _write(
    path: Path, results: dict[str, str], *, extension: bool = True, numpy: str = "2.0", xarray: str = "2025.6.1"
) -> Path:
    environment = {
        "python": "3.14.0",
        "platform": "test",
        "extension": extension,
        "numpy": numpy,
        "scipy": "1.15",
        "xarray": xarray,
    }
    path.write_text(json.dumps({"environment": environment, "results": results}), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("second", "extension", "expected"),
    [
        ({"a": "1", "b": "2"}, True, 0),
        ({"a": "1", "b": "changed"}, True, 1),
        ({"a": "1"}, True, 1),
        ({"a": "1", "b": "2", "c": "3"}, True, 1),
        ({"a": "1", "b": "2"}, False, 2),
        ({}, True, 2),
    ],
    ids=["identical", "changed digest", "missing case", "extra case", "extension differs", "empty"],
)
def test_compare_flags_every_difference(tmp_path: Path, second: dict[str, str], extension: bool, expected: int) -> None:
    first = _write(tmp_path / "first.json", {"a": "1", "b": "2"})
    other = _write(tmp_path / "second.json", second, extension=extension)

    assert identity.compare(first, other) == expected
    assert identity.compare(other, first) == expected


@pytest.mark.parametrize(("numpy", "xarray"), [("2.1", "2025.6.1"), ("2.0", "2026.1.0")])
def test_compare_refuses_recordings_from_different_versions(tmp_path: Path, numpy: str, xarray: str) -> None:
    first = _write(tmp_path / "first.json", {"a": "1"})
    other = _write(tmp_path / "second.json", {"a": "1"}, numpy=numpy, xarray=xarray)

    assert identity.compare(first, other) == 2


@pytest.mark.parametrize(
    "text",
    ["", "not json", "[]", '{"results": {"a": "1"}}', "[" * 10_000 + "]" * 10_000],
    ids=["empty", "not json", "not an object", "no environment", "too deeply nested"],
)
def test_compare_exits_2_for_a_file_that_is_not_a_recording(tmp_path: Path, text: str) -> None:
    good = _write(tmp_path / "good.json", {"a": "1"})
    bad = tmp_path / "bad.json"
    bad.write_text(text, encoding="utf-8")

    assert identity.compare(good, bad) == 2
    assert identity.compare(good, tmp_path / "missing.json") == 2


@pytest.mark.parametrize("environment", [{}, {"numpy": "2.0", "scipy": "1.15"}], ids=["empty", "incomplete"])
def test_compare_refuses_two_recordings_whose_environment_is_incomplete(tmp_path: Path, environment: dict) -> None:
    paths = [tmp_path / "first.json", tmp_path / "second.json"]
    for path in paths:
        path.write_text(json.dumps({"environment": environment, "results": {"a": "1"}}), encoding="utf-8")

    assert identity.compare(*paths) == 2


@pytest.mark.parametrize(("section", "key", "value"), [("results", "a", 1), ("environment", "extension", 1)])
def test_compare_refuses_a_field_of_the_wrong_type(tmp_path: Path, section: str, key: str, value: int) -> None:
    report = _write(tmp_path / "report.json", {"a": "1"})
    content = json.loads(report.read_text(encoding="utf-8"))
    content[section][key] = value
    report.write_text(json.dumps(content), encoding="utf-8")

    assert identity.compare(report, report) == 2


def test_a_result_is_compared_bit_for_bit_but_not_by_nan_payload() -> None:
    quiet = np.array([np.nan, 1.0])
    other_nan = quiet.view(np.uint64).copy()
    other_nan[0] |= np.uint64(1)  # a different NaN payload
    assert np.isnan(other_nan.view(np.float64)[0])

    assert _digest(quiet) == _digest(other_nan.view(np.float64))
    assert _digest(np.array([0.0])) != _digest(np.array([-0.0]))
    assert _digest(np.array([1.0])) != _digest(np.array([np.nextafter(1.0, 2.0)]))
    assert _digest(np.array([1.0])) != _digest(np.array([1.0], dtype=np.float32))


def test_the_time_and_commit_of_a_run_are_not_compared() -> None:
    def result(history: str, commit: str) -> xr.DataArray:
        return xr.DataArray(
            [1.0], dims="x", attrs={"history": history, "climate_indices_git_commit": commit, "units": "1"}
        )

    assert _digest(result("2026-12-09T10:00:00Z", "a" * 40)) == _digest(result("2026-12-10T11:00:00Z", "b" * 40))
    assert _digest(result("t", "c")) != _digest(xr.DataArray([1.0], dims="x", attrs={"units": "2"}))


def test_a_coordinates_name_and_attributes_are_compared() -> None:
    def result(coord: str = "time", units: str = "days") -> xr.DataArray:
        return xr.DataArray([1.0, 2.0], dims="x", coords={coord: ("x", [0, 1], {"units": units})})

    assert _digest(result()) == _digest(result())
    assert _digest(result()) != _digest(result(units="months"))
    assert _digest(result()) != _digest(result(coord="step"))


def test_record_uses_the_default_policy_even_when_the_caller_changes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    actual = []
    monkeypatch.setattr(identity.compute, "_native", None)
    monkeypatch.setattr(identity, "_cases", lambda: {"policy": lambda: actual.append(np.geterr())})

    with np.errstate(all="raise"):
        assert identity.record(tmp_path / "recording.json", pure_python=True) == 0
        assert np.geterr() == dict.fromkeys(("divide", "over", "under", "invalid"), "raise")

    assert actual == [
        {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"},
        {"divide": "ignore", "over": "ignore", "under": "ignore", "invalid": "ignore"},
    ]


def test_record_preserves_an_existing_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(identity.compute, "_native", None)
    monkeypatch.setattr(identity, "_cases", lambda: {"example": lambda: np.ones(1)})
    out = tmp_path / "recording.json"
    out.write_text("previous recording", encoding="utf-8")

    assert identity.record(out, pure_python=True) == 2
    assert out.read_text(encoding="utf-8") == "previous recording"


def test_a_raised_error_is_an_outcome() -> None:
    def fails() -> object:
        raise ValueError("Unsupported distribution: x")

    assert identity._outcome(fails) == "error ValueError: Unsupported distribution: x"


def test_a_result_that_cannot_be_hashed_stops_the_run() -> None:
    with pytest.raises(TypeError, match="cannot hash a set"):
        identity._outcome(lambda: {1, 2})
