"""Regression tests for the Palmer parity measurement and report comparison."""

import hashlib
import json
import subprocess
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from climate_indices import _native_backend
from climate_indices.drought import palmer
from scripts import measure_palmer_parity


@pytest.mark.parametrize("difference", ["none", "division", "index", "output", "digest", "empty", "missing digest"])
def test_compare_requires_matching_coverage_and_digests(tmp_path: Path, difference: str) -> None:
    stats = {"rust_sha256": "same"}
    entry = {"pdsi": {"pdsi": stats}, "scpdsi": {"pdsi": stats}}
    divisions = {"4002": entry, "4003": entry}
    other = {
        "none": divisions,
        "division": {"4002": entry},
        "index": {"4002": {"pdsi": entry["pdsi"]}, "4003": entry},
        "output": {"4002": {**entry, "pdsi": {**entry["pdsi"], "phdi": stats}}, "4003": entry},
        "digest": {"4002": {**entry, "pdsi": {"pdsi": {"rust_sha256": "different"}}}, "4003": entry},
        "empty": {},
        "missing digest": {"4002": {**entry, "pdsi": {"pdsi": {}}}, "4003": entry},
    }[difference]
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    first.write_text(json.dumps({"divisions": divisions}), encoding="utf-8")
    second.write_text(json.dumps({"divisions": other}), encoding="utf-8")
    expected = 0 if difference == "none" else 2 if difference in {"empty", "missing digest"} else 1
    assert measure_palmer_parity.compare([first, second], "rust") == expected
    assert measure_palmer_parity.compare([second, first], "rust") == expected


def test_compare_rejects_two_empty_reports(tmp_path: Path) -> None:
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    for report in (first, second):
        report.write_text('{"divisions": {}}', encoding="utf-8")
    assert measure_palmer_parity.compare([first, second], "rust") == 2


def test_stats_counts_a_finite_value_against_an_infinity_as_a_difference() -> None:
    """The finite-only maxima cannot see this difference, so a separate count must."""
    stats = measure_palmer_parity._stats(np.array([np.inf, -np.inf]), np.array([1.0, np.inf]))
    assert stats["infinite_mismatches"] == 2
    assert stats["nan_mismatches"] == 0
    equal = measure_palmer_parity._stats(np.array([np.inf]), np.array([np.inf]))
    assert equal["infinite_mismatches"] == 0


def test_measure_rejects_a_worker_count_below_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert measure_palmer_parity.measure(Path("parity.json"), workers=0) == 2
    assert "workers must be at least 1" in capsys.readouterr().err
    assert not (tmp_path / "parity.json").exists()


def test_measure_rejects_output_outside_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    assert measure_palmer_parity.measure(Path("../parity.json"), workers=1) == 2
    assert "output path must stay inside" in capsys.readouterr().err
    assert not (tmp_path / "parity.json").exists()


def test_division_rejects_a_backend_that_never_runs_native_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_native_backend, "EXTENSION", ModuleType("stale_extension"))
    previous = palmer._native
    with pytest.raises(RuntimeError, match="4002 pdsi: Rust kernels not called:.*palmer_pdi"):
        measure_palmer_parity._division("4002")
    assert palmer._native is previous


def test_measure_records_the_commit_and_the_lock_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stats = {
        "max_abs": 0.0,
        "max_rel": 0.0,
        "sign_mismatches": 0,
        "nan_mismatches": 0,
        "infinite_mismatches": 0,
        "rust_sha256": "same",
        "python_sha256": "same",
    }
    block = dict.fromkeys((*measure_palmer_parity.OUTPUTS, "params"), stats)

    class Pool:
        def __init__(self, workers: int) -> None: ...

        def __enter__(self) -> "Pool":
            return self

        def __exit__(self, *_: object) -> None: ...

        def map(self, _: object, names: list[str]) -> list[tuple[str, dict[str, object]]]:
            return [(name, {"pdsi": block, "scpdsi": block}) for name in names]

    monkeypatch.setattr(_native_backend, "EXTENSION", ModuleType("extension"))
    monkeypatch.setattr(measure_palmer_parity, "ProcessPoolExecutor", Pool)
    monkeypatch.chdir(tmp_path)
    assert measure_palmer_parity.measure(Path("parity.json"), workers=1) == 0
    environment = json.loads((tmp_path / "parity.json").read_text(encoding="utf-8"))["environment"]
    lock = (measure_palmer_parity.ROOT / "uv.lock").read_bytes()
    assert environment["uv_lock_sha256"] == hashlib.sha256(lock).hexdigest()
    assert len(environment["git_commit"]) == 40
    assert isinstance(environment["git_dirty"], bool)


def test_toolchain_is_read_in_the_checkout_that_pins_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """rustup picks the toolchain by directory, and the release command sheet measures from outside the checkout."""
    directories = []

    def rustc(command: list[str], *, cwd: Path, **_: object) -> subprocess.CompletedProcess[str]:
        directories.append(cwd)
        return subprocess.CompletedProcess(command, returncode=0, stdout="rustc 1.99.0")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(measure_palmer_parity.shutil, "which", lambda _: "rustc")
    monkeypatch.setattr(measure_palmer_parity.subprocess, "run", rustc)
    assert measure_palmer_parity._toolchain()["rustc"] == "rustc 1.99.0"
    assert set(directories) == {measure_palmer_parity.ROOT}
    assert (measure_palmer_parity.ROOT / "rust-toolchain.toml").is_file()
