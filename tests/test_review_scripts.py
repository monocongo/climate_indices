"""Regression tests for release-support scripts."""

from __future__ import annotations

import argparse
import base64
import gc
import importlib.util
import json
import logging
import os
import signal
import subprocess
import sys
import time
import weakref
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, relative_path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


generate_llms_txt = _load_script(
    "generate_llms_txt",
    "scripts/generate_llms_txt.py",
)
try:
    prepare_noaa_eddi_fixtures: ModuleType | None = _load_script(
        "prepare_noaa_eddi_fixtures",
        "scripts/prepare_noaa_eddi_fixtures.py",
    )
except ModuleNotFoundError:
    # `requests` is declared in the script's own PEP 723 metadata, not the
    # project's `test` dependency group, so it is absent under `uv sync
    # --group test` (e.g. the minimum-dependencies CI job).
    prepare_noaa_eddi_fixtures = None

characterize_compound_bootstrap = _load_script(
    "characterize_compound_bootstrap",
    "scripts/characterize_compound_bootstrap.py",
)
measure_compound_xarray_memory = _load_script(
    "measure_compound_xarray_memory",
    "scripts/measure_compound_xarray_memory.py",
)


sync_required_checks = _load_script("sync_required_checks", "scripts/sync_required_checks.py")
isolate_debilt = _load_script("isolate_debilt_spi_fit_path", "scripts/isolate_debilt_spi_fit_path.py")
spei_gamma_conditioning = _load_script(
    "measure_spei_gamma_conditioning",
    "scripts/measure_spei_gamma_conditioning.py",
)


def test_debilt_rejects_unverified_data_before_starting_a_comparator(monkeypatch: pytest.MonkeyPatch) -> None:
    run = Mock()
    monkeypatch.setattr(isolate_debilt, "run_in_pin", run)
    with pytest.raises(SystemExit, match="not the pinned input"):
        isolate_debilt.main(b"not the De Bilt CSV")
    run.assert_not_called()


def test_debilt_agreement_reports_small_differences_and_paired_values() -> None:
    first = {"2000-01": 0.0, "2000-02": 1.0}
    second = {"2000-02": 1.0, "2000-01": 1e-6}
    result = isolate_debilt.agreement(first, second)
    assert result["months"] == 2
    assert result["max"] == 1e-6
    assert result["worst_month"] == "2000-01"
    assert result["worst_month_values"] == [0.0, 1e-6]
    with pytest.raises(ValueError, match="same nonempty set"):
        isolate_debilt.agreement(first, {"2000-02": 1.0})


def test_spei_gamma_conditioning_rejects_unverified_data_before_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    run = Mock()
    monkeypatch.setattr(spei_gamma_conditioning, "run_in_vonk_env", run)
    with pytest.raises(SystemExit, match="not the pinned input"):
        spei_gamma_conditioning.main(b"not the De Bilt CSV")
    run.assert_not_called()


def test_spei_gamma_conditioning_perturbation_is_deterministic_and_preserves_zeros() -> None:
    values = np.array([0.0, 1.5, 42.0, np.nan, 0.0, 120.25], dtype=np.float64)
    first = spei_gamma_conditioning.perturb_relative(values, "0101")
    second = spei_gamma_conditioning.perturb_relative(values, "0101")
    other = spei_gamma_conditioning.perturb_relative(values, "0102")
    assert np.array_equal(first, second, equal_nan=True)
    assert first[0] == 0.0
    assert first[4] == 0.0
    assert np.isnan(first[3])
    nonzero = np.array([1, 2, 5])
    assert not np.array_equal(first[nonzero], other[nonzero])
    rel_diff = np.abs(first[nonzero] - values[nonzero]) / np.abs(values[nonzero])
    assert np.all(rel_diff <= spei_gamma_conditioning.REL_EPS * (1.0 + 1e-9))
    assert np.any(rel_diff > 0.0)


def test_spei_gamma_conditioning_usdm_category_edges_match_protocol() -> None:
    from climate_indices import suitability

    # Protocol upper-inclusive boundaries: <= -2.0 is D4 (5), ..., (-0.8, -0.5] is D0 (1), > -0.5 is none (0).
    values = np.array([-np.inf, -2.5, -2.0, -1.999, -1.6, -1.3, -0.8, -0.5, -0.499, 0.0, np.inf, np.nan])
    expected = np.array([-1, 5, 5, 4, 4, 3, 2, 1, 0, 0, -1, -1], dtype=np.int8)
    np.testing.assert_array_equal(spei_gamma_conditioning.usdm_category(values), expected)
    # Cross-check against climate_indices.suitability.drought_category on finite edges and neighbors.
    probe = np.array([-2.5, -2.0, -2.0 + 1e-12, -1.6, -1.3, -0.8, -0.5, -0.5 + 1e-12, 0.5])
    np.testing.assert_array_equal(
        spei_gamma_conditioning.usdm_category(probe),
        suitability.drought_category(probe, output_scale="normal").astype(np.int8),
    )
    shifted = np.array([-np.inf, -2.5, -1.999, -1.999, -1.6, -1.3, -0.8, -0.499, -0.499, np.nan, np.inf, 0.0])
    # Only index 2 (D4 -> D3) and index 7 (D0 -> none) change among finite pairs.
    assert spei_gamma_conditioning.count_usdm_class_changes(values, shifted) == 2


def test_spei_gamma_conditioning_summarize_dataset_stratifies_regimes() -> None:
    rows: list[dict[str, Any]] = [
        {
            "unit": "0101",
            "scale": 1,
            "month": 1,
            "shape": 0.6,
            "shape_pert": 0.9,
            "sd_ratio": 1.05,
            "ll_gap_norm": 40.0,
            "max_diff_rel1e14": 1.2,
            "usdm_changes_rel1e14": 3,
            "non_finite_rel1e14": 0,
            "mask_mismatch_rel1e14": 0,
        },
        {
            "unit": "0101",
            "scale": 1,
            "month": 2,
            "shape": 12.0,
            "shape_pert": 12.0,
            "sd_ratio": None,
            "ll_gap_norm": 2.0,
            "max_diff_rel1e14": 1e-12,
            "usdm_changes_rel1e14": 0,
            "non_finite_rel1e14": 1,
            "mask_mismatch_rel1e14": 0,
        },
        {
            "unit": "0102",
            "scale": 1,
            "month": 3,
            "shape": 600.0,
            "shape_pert": 610.0,
            "sd_ratio": 2.1,
            "ll_gap_norm": -25.0,
            "max_diff_rel1e14": 0.02,
            "usdm_changes_rel1e14": 1,
            "non_finite_rel1e14": 0,
            "mask_mismatch_rel1e14": 0,
        },
        {"unit": "0103", "scale": 3, "error": "direct: FitError: synthetic"},
    ]
    summary = spei_gamma_conditioning.summarize_dataset(rows, n_units=3)
    assert len(summary["errors"]) == 1
    s1 = summary["by_scale"]["1"]
    assert s1["total_fits"] == 3
    assert s1["shape_gt_50"] == 1
    assert s1["shape_gt_500"] == 1
    assert s1["shape_lt_1"] == 1
    assert s1["stalled_ll_below_norm_by_1"] == 1
    assert s1["stalled_with_shape_gt_50"] == 1
    assert s1["sd_ratio_off_by_15pct"] == 1
    assert s1["max_sd_ratio"]["value"] == pytest.approx(2.1)
    assert s1["min_ll_gap_norm"]["value"] == pytest.approx(-25.0)
    assert s1["non_finite_excluded_rel1e14"] == 1
    assert s1["mask_mismatch_rel1e14"] == 0
    assert s1["units_with_shape_gt_50"] == 1
    assert s1["units_with_shape_gt_50_and_rel1e14_gt_5e-3"] == 1
    assert s1["rel1e14"]["shape_gt_50"]["max"] == pytest.approx(0.02)
    assert s1["rel1e14"]["shape_gt_50"]["above_1e-2"] == 1
    assert s1["rel1e14"]["shape_gt_50"]["months_with_usdm_class_change"] == 1
    assert s1["rel1e14"]["shape_lt_1"]["max"] == pytest.approx(1.2)
    assert s1["rel1e14"]["shape_1_to_50"]["above_1e-6"] == 0
    # Scale 12 has no rows: empty regimes report count=0 and None statistics.
    s12 = summary["by_scale"]["12"]
    assert s12["total_fits"] == 0
    assert s12["share_shape_gt_50"] is None
    assert s12["max_sd_ratio"] is None
    assert s12["min_ll_gap_norm"] is None
    assert s12["rel1e14"]["shape_gt_50"]["count"] == 0
    assert s12["rel1e14"]["shape_gt_50"]["median"] is None


def test_spei_gamma_conditioning_analyze_unit_and_direct_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    import pandas as pd

    monkeypatch.setattr(spei_gamma_conditioning, "SCALES", (1, 3))
    values = [10.0 + (i % 7) + (i // 12) * 0.5 for i in range(48)]
    # Month 1 (Jan) is constant 0.0 to exercise n_zeros > 0 and sd_ratio is None.
    for i in range(0, 48, 12):
        values[i] = 0.0

    calls: list[int] = []

    def fake_fit(
        monthly: pd.Series, scale: int, *, verify_spi: bool = False
    ) -> tuple[pd.Series, dict[int, tuple[float, float, float]]]:
        calls.append(scale)
        # Fail only on the direct-sum call (3rd call for scale=3: scale=1 on length 46).
        if scale == 1 and len(monthly) == 46:
            raise RuntimeError("direct-sum fit failed")
        rolled = monthly.rolling(scale).sum().dropna()
        out = pd.Series(np.linspace(-1.5, 1.5, len(rolled)), index=rolled.index, dtype=float)
        params = {m: (10.0 + m, -2.0, 1.5) for m in range(1, 13)}
        return out, params

    monkeypatch.setattr(spei_gamma_conditioning, "_fit_spei_gamma", fake_fit)
    rows = spei_gamma_conditioning._analyze_unit(("stub", values, "2000-01-01", False))
    errors = [r for r in rows if "error" in r]
    assert len(errors) == 1
    assert errors[0]["scale"] == 3
    assert "direct: RuntimeError: direct-sum fit failed" in errors[0]["error"]
    jan_s1 = next(r for r in rows if "error" not in r and r["scale"] == 1 and r["month"] == 1)
    assert jan_s1["n_zeros"] == 4
    assert jan_s1["sd_ratio"] is None
    assert jan_s1["max_diff_direct"] is None
    feb_s3 = next(r for r in rows if "error" not in r and r["scale"] == 3 and r["month"] == 2)
    assert feb_s3["max_diff_direct"] is None
    assert feb_s3["shape_direct"] is None
    assert feb_s3["max_accum_diff_direct"] is not None


def test_spei_gamma_conditioning_main_guards_and_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib as hl

    fake_csv = b"date,Prec [m/d] 260_DEBILT\n2000-01-01,0.001\n"
    fake_sha = hl.sha256(fake_csv).hexdigest()
    monkeypatch.setattr(spei_gamma_conditioning, "DEBILT_SHA256", fake_sha)
    monkeypatch.setattr(spei_gamma_conditioning, "ROOT", tmp_path)
    palmer_dir = tmp_path / "tests" / "fixture" / "palmer"
    (palmer_dir / "0101").mkdir(parents=True)
    monkeypatch.setattr(spei_gamma_conditioning, "PALMER_DIR", palmer_dir)
    monkeypatch.setattr(spei_gamma_conditioning, "EXPECTED_PALMER_DIVISIONS", 2)
    monkeypatch.setattr(spei_gamma_conditioning, "EXPECTED_PALMER_MONTHS", 4)
    np.save(palmer_dir / "0101" / "precips.npy", np.array([1.0, 2.0, 3.0, 4.0]))

    # Guard 1: wrong division count
    with pytest.raises(SystemExit, match="expected 2 Palmer divisions"):
        spei_gamma_conditioning.main(fake_csv)

    # Guard 2: wrong array shape
    (palmer_dir / "0102").mkdir(parents=True)
    np.save(palmer_dir / "0102" / "precips.npy", np.array([1.0, 2.0]))
    with pytest.raises(SystemExit, match="expected \\(4,\\)"):
        spei_gamma_conditioning.main(fake_csv)

    # Guard 3: T1/precip digest mismatch
    np.save(palmer_dir / "0102" / "precips.npy", np.array([1.0, 2.0, 3.0, 4.0]))
    checksums = tmp_path / "checksums.json"
    checksums.write_text(json.dumps({"precip": {"files": 2, "sha256": "0" * 64}}), encoding="utf-8")
    monkeypatch.setattr(spei_gamma_conditioning, "T1_CHECKSUMS", checksums)
    with pytest.raises(SystemExit, match="does not match"):
        spei_gamma_conditioning.main(fake_csv)

    # Success path with matching digest and stubbed worker
    precip_files = {path: path.read_bytes() for path in palmer_dir.glob("*/precips.npy")}
    good_digest = spei_gamma_conditioning.subset_digest(precip_files, root=tmp_path)
    checksums.write_text(json.dumps({"precip": {"files": 2, "sha256": good_digest}}), encoding="utf-8")
    captured: list[dict[str, Any]] = []
    worker_result: dict[str, Any] = {
        "software": {"platform": "test-os", "python": "3.12.13", "spei": "0.8.3"},
        "debilt_months": 1,
        "debilt_span": "2000-01 to 2000-01",
        "debilt_rows": [],
        "palmer_rows": [],
        "unit_check_inches_vs_mm": {},
    }

    changed_path = palmer_dir / "0101" / "precips.npy"

    def fake_worker(payload: dict[str, Any]) -> dict[str, Any]:
        np.save(changed_path, np.zeros(4))
        captured.append(payload)
        return worker_result

    monkeypatch.setattr(spei_gamma_conditioning, "run_in_vonk_env", fake_worker)
    report = spei_gamma_conditioning.main(fake_csv)
    assert len(captured) == 1
    assert captured[0]["debilt_csv_text"] == fake_csv.decode("utf-8")
    assert captured[0]["palmer_precip"] == {"0101": [1.0, 2.0, 3.0, 4.0], "0102": [1.0, 2.0, 3.0, 4.0]}
    changed_path.write_bytes(precip_files[changed_path])
    assert report["inputs"]["debilt_sha256"] == fake_sha
    assert report["inputs"]["palmer_precip_sha256"] == good_digest
    assert report["inputs"]["palmer_divisions"] == 2
    assert report["software"]["platform"] == "test-os"

    for dataset in ("debilt", "palmer"):
        error_row = {"unit": dataset, "scale": 3, "error": "direct: FitError: synthetic"}
        failed = {**worker_result, f"{dataset}_rows": [error_row]}
        monkeypatch.setattr(spei_gamma_conditioning, "run_in_vonk_env", Mock(return_value=failed))
        with pytest.raises(SystemExit, match=rf"fit failed for {dataset} at SPI-3: direct: FitError"):
            spei_gamma_conditioning.main(fake_csv)


@pytest.mark.skipif(os.name != "posix", reason="The measurement worker requires POSIX process groups")
def test_spei_gamma_conditioning_run_in_vonk_env_argv_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    process = MagicMock(pid=4321, returncode=0)
    process.__enter__.return_value = process
    process.communicate.return_value = (b'log line\nRESULT {"ok": true}\n', b"")
    popen = Mock(return_value=process)
    monkeypatch.setattr(spei_gamma_conditioning.subprocess, "Popen", popen)
    result = spei_gamma_conditioning.run_in_vonk_env({"k": 1})
    assert result == {"ok": True}
    argv = popen.call_args.args[0]
    assert argv[:5] == ["uv", "run", "--locked", "--project", str(spei_gamma_conditioning.VONK_SPEI_PROJECT)]
    assert argv[5:7] == ["python", "-I"]
    assert argv[-1] == "--worker"
    assert popen.call_args.kwargs["start_new_session"] is True

    process.communicate.return_value = (b"RESULT {not-json}\n", b"")
    with pytest.raises(SystemExit, match="invalid JSON"):
        spei_gamma_conditioning.run_in_vonk_env({"k": 1})

    process.communicate.return_value = (b"no marker here\n", b"")
    with pytest.raises(SystemExit, match="emitted no RESULT line"):
        spei_gamma_conditioning.run_in_vonk_env({"k": 1})

    process.returncode = 1
    process.communicate.return_value = (b"", b"boom")
    with pytest.raises(SystemExit, match="worker failed: boom"):
        spei_gamma_conditioning.run_in_vonk_env({"k": 1})

    # a timeout kills the whole session: uv, the worker, and its process pool
    killpg = Mock()
    monkeypatch.setattr(spei_gamma_conditioning.os, "killpg", killpg, raising=False)
    process.communicate.side_effect = [
        spei_gamma_conditioning.subprocess.TimeoutExpired(cmd="uv", timeout=600),
        (b"", b""),
    ]
    with pytest.raises(SystemExit, match="exceeded 600 seconds"):
        spei_gamma_conditioning.run_in_vonk_env({"k": 1})
    killpg.assert_called_once_with(4321, spei_gamma_conditioning.signal.SIGKILL)

    # Preserve Ctrl-C even if the detached group already exited before cleanup.
    killpg.reset_mock()
    killpg.side_effect = ProcessLookupError
    process.communicate.side_effect = [KeyboardInterrupt(), (b"", b"")]
    with pytest.raises(KeyboardInterrupt):
        spei_gamma_conditioning.run_in_vonk_env({"k": 1})
    killpg.assert_called_once_with(4321, spei_gamma_conditioning.signal.SIGKILL)


# Stands in for `uv run`: starts a descendant that holds none of the worker's pipes, so
# only a process-group kill (not the pipes closing) can end it, then waits to be killed.
_GROUP_CHILD = """
import os, subprocess, sys, time
descendant = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(30)"],
    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
with open(sys.argv[1] + ".tmp", "w") as handle:
    handle.write(str(descendant.pid))
os.replace(sys.argv[1] + ".tmp", sys.argv[1])
time.sleep(30)
"""


def _zombie(pid: int) -> bool:
    # A killed orphan stays a zombie where PID 1 never reaps (e.g. pytest as a container's PID 1).
    if Path("/proc/self/stat").exists():  # procfs: no `ps` needed in slim containers
        try:
            return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] == "Z"
        except (OSError, IndexError):
            return False
    ps = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False)
    return ps.stdout.lstrip().startswith("Z")


def _exited(pid: int, *, within: float = 10.0) -> bool:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        if _zombie(pid):
            return True
        time.sleep(0.05)
    return False


@pytest.mark.skipif(os.name != "posix", reason="Zombie processes are POSIX-only")
def test_exited_counts_a_zombie_but_not_a_running_process() -> None:
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert not _exited(process.pid, within=0.2)
        process.kill()  # left unreaped: a zombie that still answers os.kill(pid, 0)
        assert _exited(process.pid)
    finally:
        process.kill()
        process.wait()


@pytest.mark.skipif(os.name != "posix", reason="The measurement worker requires POSIX process groups")
@pytest.mark.parametrize("interrupt", [False, True], ids=["timeout", "interrupt"])
def test_spei_gamma_conditioning_cleanup_terminates_worker_descendants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: bool
) -> None:
    pid_file = tmp_path / "descendant.pid"

    class GroupChild(subprocess.Popen):
        # Swap only the command: the script's own Popen options, start_new_session included, still apply.
        def __init__(self, args: Any, **kwargs: Any) -> None:
            super().__init__([sys.executable, "-c", _GROUP_CHILD, str(pid_file)], **kwargs)

        def communicate(self, input: Any = None, timeout: float | None = None) -> Any:
            if input is None:  # the drain after cleanup; bounded so a surviving group fails fast
                return super().communicate(timeout=10)
            deadline = time.monotonic() + 10
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            if interrupt:
                raise KeyboardInterrupt
            return super().communicate(input, timeout=0.1)

    monkeypatch.setattr(subprocess, "Popen", GroupChild)
    with pytest.raises(KeyboardInterrupt if interrupt else SystemExit):
        spei_gamma_conditioning.run_in_vonk_env({"k": 1})
    monkeypatch.undo()  # _exited may shell out to `ps` through the real Popen
    descendant = int(pid_file.read_text())
    if not _exited(descendant):
        os.kill(descendant, signal.SIGKILL)
        pytest.fail(f"worker descendant {descendant} survived cleanup")


@pytest.mark.parametrize(
    "old,new",
    [
        ("        os: [ubuntu-latest]", "        features: [default]\n        os: [ubuntu-latest]"),
        (
            "        python-version: ['3.11', '3.12', '3.13', '3.14', '3.15']\n        os: [ubuntu-latest]",
            "        os: [ubuntu-latest]\n        python-version: ['3.11', '3.12', '3.13', '3.14', '3.15']",
        ),
        ("        include:", "        exclude:"),
        ("      matrix:\n", "      matrix: unsupported\n"),
        ("            os: macos-latest", "            os: macos-latest\n            features: default"),
        (
            "        python-version: ['3.11', '3.12', '3.13', '3.14', '3.15']",
            "        python-version: ${{ inputs.pythons }}",
        ),
        ("    runs-on:", "    name: Python tests\n    runs-on:"),
        ("    runs-on:", "    if: github.event_name != 'pull_request'\n    runs-on:"),
        ("    runs-on:", "    needs: test-full\n    runs-on:"),
    ],
)
def test_required_check_parser_rejects_unsupported_jobs(old: str, new: str) -> None:
    workflow = (ROOT / sync_required_checks.WORKFLOW).read_text(encoding="utf-8")
    body = sync_required_checks._job_text(workflow, "test")
    assert old in body
    changed_body = body.replace(old, new)
    with pytest.raises(ValueError):
        sync_required_checks._job_contexts("test", changed_body)


@pytest.mark.parametrize("include", [False, True])
def test_required_check_parser_preserves_matrix_contexts(include: bool) -> None:
    body = (
        "    strategy:\n"
        "      matrix:\n"
        "        python-version: [\"3.11\", '3.14']\n"
        "        os: [ubuntu-latest, macos-latest]\n"
    )
    expected = {
        f"test ({python}, {system})" for python in ("3.11", "3.14") for system in ("ubuntu-latest", "macos-latest")
    }
    if include:
        body += "        include:\n          - python-version: '3.12'\n            os: windows-latest\n"
        expected.add("test (3.12, windows-latest)")
    body += "\n    steps: []\n"
    assert sync_required_checks._job_contexts("test", body) == expected


@pytest.mark.parametrize("condition", ["always()", "${{ always() }}"])
def test_required_check_parser_accepts_always(condition: str) -> None:
    body = f"    if: {condition}\n    needs: test-full\n    steps: []\n"
    assert sync_required_checks._job_contexts("lint", body) == {"lint"}


@pytest.mark.parametrize("job", sorted(sync_required_checks.REQUIRED_JOBS))
def test_required_check_apply_rejects_missing_job(job: str, monkeypatch: pytest.MonkeyPatch) -> None:
    declared = [check for check in sync_required_checks.declared_checks() if check.split(" (", 1)[0] != job]
    monkeypatch.setattr(sync_required_checks, "declared_checks", lambda: declared)
    api = Mock(side_effect=AssertionError("Invalid input must not reach GitHub"))
    monkeypatch.setattr(sync_required_checks, "_gh_api", api)
    assert sync_required_checks.main(["--apply"]) == 1
    api.assert_not_called()


@pytest.mark.parametrize(
    "scenario,expected",
    [
        ("report", 0),
        ("apply", 0),
        ("mismatch", 1),
        ("stale", 1),
        ("changed", 1),
        ("invalid-json", 1),
        ("duplicate", 1),
        ("unsupported", 1),
    ],
)
def test_required_check_sync_write_safeguards(scenario: str, expected: int, monkeypatch: pytest.MonkeyPatch) -> None:
    script = sync_required_checks
    declared = script.declared_checks()
    payload = {"strict": True, "contexts": ["old"], "checks": [{"context": "old", "app_id": script.ACTIONS_APP_ID}]}
    reads = 0
    writes: list[tuple[str, dict[str, Any]]] = []

    def api(path: str, repo: str | None, *, method: str | None = None, input_data: Any = None) -> str:
        nonlocal reads
        assert repo == "owner/repo"
        if method == "PATCH":
            writes.append((path, input_data))
            return "{}"
        if "/contents/" in path:
            if scenario == "invalid-json":
                return "not json"
            relative = path.split("/contents/", 1)[1].split("?", 1)[0]
            content = b"stale" if scenario == "stale" else (ROOT / relative).read_bytes()
            return json.dumps({"content": base64.b64encode(content).decode()})
        reads += 1
        if writes:
            return json.dumps({"contexts": ["wrong"] if scenario == "mismatch" else declared})
        return json.dumps({**payload, "strict": False} if scenario == "changed" and reads == 2 else payload)

    monkeypatch.setattr(script, "_gh_api", api)
    if scenario == "duplicate":
        monkeypatch.setattr(script, "declared_checks", lambda: declared + declared[:1])
    if scenario == "unsupported":

        def unsupported() -> set[str]:
            raise ValueError("unsupported matrix")

        monkeypatch.setattr(script, "workflow_contexts", unsupported)
    argv = ["--repo", "owner/repo", "--branch", "release/next"]
    assert script.main(argv + ([] if scenario == "report" else ["--apply"])) == expected
    if scenario in {"apply", "mismatch"}:
        assert writes == [
            (
                "repos/{owner}/{repo}/branches/release%2Fnext/protection/required_status_checks",
                {"strict": True, "checks": [{"context": check, "app_id": script.ACTIONS_APP_ID} for check in declared]},
            )
        ]
    else:
        assert writes == []


def test_required_check_api_keeps_arguments_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    run = Mock(return_value=argparse.Namespace(returncode=0, stdout="{}"))
    monkeypatch.setattr(sync_required_checks.subprocess, "run", run)
    endpoint = "repos/{owner}/{repo}/branches/main/protection/required_status_checks"
    sync_required_checks._gh_api(endpoint, "owner/repo", method="PATCH", input_data={"checks": []})
    assert run.call_args.args[0] == [
        "gh",
        "api",
        "-X",
        "PATCH",
        "--input",
        "-",
        "--",
        "repos/owner/repo/branches/main/protection/required_status_checks",
    ]
    assert json.loads(run.call_args.kwargs["input"]) == {"checks": []}
    run.reset_mock()
    for repo in ("--hostname=evil", "owner/repo?query", "owner/repo/extra", "owner/repo\n--hostname=evil"):
        with pytest.raises(ValueError):
            sync_required_checks._gh_api(endpoint, repo)
    for path in ("--hostname=evil", "https://example.com/repos/owner/repo", "repos/owner/repo/branches/main"):
        with pytest.raises(ValueError):
            sync_required_checks._gh_api(path, None)
    run.assert_not_called()


@pytest.mark.parametrize(
    "branch,encoded",
    [
        ("release/next", "release%2Fnext"),
        ("--hostname=evil", "--hostname%3Devil"),
        ("main?ref=evil&x=y", "main%3Fref%3Devil%26x%3Dy"),
        ("main\n--hostname=evil", "main%0A--hostname%3Devil"),
        ("main; echo bad", "main%3B%20echo%20bad"),
    ],
)
def test_required_check_live_encodes_branch(monkeypatch: pytest.MonkeyPatch, branch: str, encoded: str) -> None:
    run = Mock(return_value=argparse.Namespace(returncode=0, stdout=json.dumps({"contexts": []})))
    monkeypatch.setattr(sync_required_checks.subprocess, "run", run)
    assert sync_required_checks.live_checks(None, branch) == ({"contexts": []}, [])
    assert run.call_args.args[0] == [
        "gh",
        "api",
        "--",
        f"repos/{{owner}}/{{repo}}/branches/{encoded}/protection/required_status_checks",
    ]


def test_characterization_output_accepts_only_json_below_design_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "docs" / "design"
    monkeypatch.setattr(characterize_compound_bootstrap, "OUTPUT_ROOT", root)
    monkeypatch.chdir(tmp_path)
    assert characterize_compound_bootstrap._output_path("docs/design/nested/report.json") == root / "nested/report.json"
    for path in (
        tmp_path / "outside.json",
        root / "../outside.json",
        root / "nested/../../outside.json",
        root / "report.txt",
    ):
        with pytest.raises(argparse.ArgumentTypeError, match="JSON file below"):
            characterize_compound_bootstrap._output_path(str(path))


@pytest.mark.parametrize("directory_link", [True, False])
def test_characterization_output_rejects_symlink_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, directory_link: bool
) -> None:
    root = tmp_path / "design"
    root.mkdir()
    outside = tmp_path / ("outside" if directory_link else "outside.json")
    link = root / ("link" if directory_link else "link.json")
    link.symlink_to(outside, target_is_directory=directory_link)
    monkeypatch.setattr(characterize_compound_bootstrap, "OUTPUT_ROOT", root)
    with pytest.raises(argparse.ArgumentTypeError, match="JSON file below"):
        characterize_compound_bootstrap._output_path(str(link / "report.json" if directory_link else link))


def test_compare_versions_local_ref_rejects_option_like_values() -> None:
    """--local-ref reaches git through uv, so option-like or URL-breaking refs must fail at parse time."""
    pytest.importorskip("matplotlib")  # the script's own PEP 723 dependency, not in the test group
    compare_versions = _load_script("compare_versions", "scripts/compare_versions.py")
    parser = compare_versions.build_arg_parser()
    for ref in ("HEAD", "main", "v2.3.0", "v2.3.0+local", "origin/fix/issue-1", "fix/spi+spei", "HEAD~1", "abc123^"):
        assert parser.parse_args([f"--local-ref={ref}"]).local_ref == ref
    for ref in ("", "-x", "--upload-pack=touch /tmp/pwned", "main@evil", "a b"):
        with pytest.raises(SystemExit):
            parser.parse_args([f"--local-ref={ref}"])


def test_characterization_writes_a_validated_json_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(characterize_compound_bootstrap, "OUTPUT_ROOT", tmp_path)
    output = tmp_path / "nested" / "report.json"
    report = {"passed": False, "results": []}
    characterize_compound_bootstrap._write_report(output, report)
    assert json.loads(output.read_text(encoding="utf-8")) == report


@pytest.mark.parametrize("directory_link", [True, False])
def test_characterization_rechecks_output_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, directory_link: bool
) -> None:
    root = tmp_path / "design"
    root.mkdir()
    monkeypatch.setattr(characterize_compound_bootstrap, "OUTPUT_ROOT", root)
    output = characterize_compound_bootstrap._output_path(root / "nested" / "report.json")
    outside = tmp_path / ("outside" if directory_link else "outside.json")
    link = root / "nested" if directory_link else output
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside, target_is_directory=directory_link)
    with pytest.raises(argparse.ArgumentTypeError, match="JSON file below"):
        characterize_compound_bootstrap._write_report(output, {})
    assert not outside.exists()


def test_characterization_reduced_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    script = characterize_compound_bootstrap
    monkeypatch.setattr(script, "TRIALS", 2)
    monkeypatch.setattr(script, "YEARS", 60)
    monkeypatch.setattr(script, "RESAMPLES", 9)
    previous_disable = logging.root.manager.disable
    try:
        report = script.characterize(groups=("replication",))
    finally:
        logging.disable(previous_disable)
    assert len(report["results"]) == len(script.SCENARIOS) * len(script.STATISTICS) * len(script.LENGTHS)
    assert report["configuration"]["trials"] == 2
    assert {scenario["scenario"] for scenario in report["scenarios"]} == {name for name, _, _ in script.SCENARIOS}
    for result in report["results"]:
        assert len(result["truth"]) == len(result["covered"]) == 12
        assert all(0 <= count <= 2 for count in result["covered"])
        assert all(0 <= count <= 2 for count in result["rejected"])
        assert (result["null_gate_passed"] is None) == (result["rho"] != 0)
    assert report["passed"] == all(
        result["coverage_gate_passed"] and result["null_gate_passed"] is not False for result in report["results"]
    )
    # A subset run names the groups it requested and executed.
    assert report["complete_plan"] is False
    assert report["configuration"]["requested_groups"] == ["replication"]
    assert report["configuration"]["executed_groups"] == ["replication"]


def test_characterization_never_passes_without_measured_cases() -> None:
    script = characterize_compound_bootstrap
    previous_disable = logging.root.manager.disable
    try:
        report = script.characterize(groups=())
    finally:
        logging.disable(previous_disable)
    # An empty selection must not pass through `all([])`.
    assert report["results"] == []
    assert report["passed"] is False
    assert report["complete_plan"] is False
    assert report["configuration"]["requested_groups"] == []
    assert report["configuration"]["executed_groups"] == []


def test_characterization_plan_is_predeclared_and_streams_are_unique() -> None:
    script = characterize_compound_bootstrap
    scenarios = script._plan()
    assert [scenario.group for scenario in scenarios] == [
        *(["replication"] * 4),
        *(["record_length"] * 6),
        *(["persistence"] * 4),
        *(["lagged_conditioning"] * 6),
        *(["hazard_frequency"] * 9),
        *(["dependent_hazards"] * 3),
        *(["default_resamples"] * 4),
    ]
    # A repeated stream index would silently reuse another scenario's draws.
    assert len({scenario.stream for scenario in scenarios}) == len(scenarios)
    assert [(scenario.moving_average_months, scenario.rho) for scenario in scenarios[:4]] == [
        (width, rho) for _, width, rho in script.SCENARIOS
    ]
    assert {scenario.resamples for scenario in scenarios if scenario.group == "default_resamples"} == {1999}
    assert all(
        scenario.resamples == script.RESAMPLES for scenario in scenarios if scenario.group != "default_resamples"
    )
    assert {scenario.lag_window for scenario in scenarios if scenario.group == "lagged_conditioning"} == {
        (0, 1),
        (0, 3),
        (1, 3),
    }
    # Lagged conditioning is defined for the conditional statistic only.
    assert all(
        scenario.statistics == ("conditional_probability",) for scenario in scenarios if scenario.lag_window != (0, 0)
    )
    short = [scenario for scenario in scenarios if scenario.group == "record_length"]
    assert {scenario.years for scenario in short} == {30, 60, 100}
    # Every record-length scenario also requests the ten-block edge at six-year blocks.
    assert all(6 in scenario.lengths for scenario in short)


def test_lagged_truth_matches_the_closed_form_at_zero_lag() -> None:
    """The simulation reference agrees with quadrature, which validates it for nonzero lags."""
    script = characterize_compound_bootstrap
    scenario = script.Scenario(
        "check", "lagged_conditioning", 0, 1, 0.0, "seasonal", 200, 399, (0, 0), script.CONDITIONAL, (6,)
    )
    analytic = script._analytic_truths(scenario)["conditional_probability"]
    np.testing.assert_allclose(script._lagged_truth(scenario), analytic, rtol=0, atol=0.02)


def test_structural_guard_months_are_excluded_from_the_gates() -> None:
    script = characterize_compound_bootstrap
    scenario = script._plan()[0]
    tail = 0.01 / 864
    case = script.Case(
        covered=np.full(12, script.TRIALS, dtype=np.int64),
        rejected=np.zeros(12, dtype=np.int64),
        intervals=np.full(12, script.TRIALS, dtype=np.int64),
        p_values=np.full(12, script.TRIALS, dtype=np.int64),
        structural=np.zeros(12, dtype=np.int64),
        few_blocks=np.zeros(12, dtype=np.int64),
        length=6,
        decisions=np.zeros((script.TRIALS, 12), dtype=bool),
    )
    truth = np.full(12, 0.5)
    result = script._case_result(scenario, "joint_probability", 6, case, truth, tail)
    assert result["coverage_gate_passed"] is True
    assert result["null_gate_passed"] is True
    assert result["minimum_covered_records"] == [109] * 12
    assert result["maximum_null_rejections"] == [19] * 12
    case.covered[0] = 100
    assert script._case_result(scenario, "joint_probability", 6, case, truth, tail)["coverage_gate_passed"] is False
    # A month the library refused on every record is not inferable, so it leaves the gate.
    case.structural[0] = script.TRIALS
    result = script._case_result(scenario, "joint_probability", 6, case, truth, tail)
    assert result["coverage_gate_passed"] is True
    assert result["structural_exclusions"][0] == script.TRIALS
    assert result["inferable_records"][0] == 0
    # A partial exclusion judges the month on the records that carry an inference.
    case.covered[0] = script.TRIALS
    case.structural[1] = 64
    case.covered[1] = 61
    result = script._case_result(scenario, "joint_probability", 6, case, truth, tail)
    assert result["inferable_records"][1] == 64
    assert result["minimum_covered_records"][1] < 61
    assert result["coverage_gate_passed"] is True
    assert result["null_gate_passed"] is True
    # Each Wilson interval uses the same eligible denominator as its count.
    interval = result["coverage_wilson_95"][1]
    assert interval is not None
    assert interval[0] < 61 / 64 < interval[1]
    # A month with no inferable record has no interval to report.
    assert result["coverage_wilson_95"][0] is None
    assert result["rejection_wilson_95"][0] is None
    # A missing p-value fails the null gate unless the month carries a structural guard.
    case.p_values[2] = script.TRIALS - 1
    assert script._case_result(scenario, "joint_probability", 6, case, truth, tail)["null_gate_passed"] is False


def test_memory_budget_reproduces_the_design_figures() -> None:
    """The planning formula gives the ~1.97 GB daily and ~81 MB monthly figures that ADR-0022 quotes."""
    script = measure_compound_xarray_memory
    assert script._budget(36_524, 1_000) == 54 * 36_524 * 1_000
    assert round(script._budget(36_524, 1_000) / 1e9, 2) == 1.97
    assert script._budget(1_200, 1_000, resamples=1_999) == 54 * 1_200 * 1_000 + 8 * 1_999 * 1_000
    assert round(script._budget(1_200, 1_000, resamples=1_999) / 1e6) == 81


@pytest.mark.parametrize("prepared", [False, True])
def test_memory_measurement_keeps_only_counted_inputs_live(monkeypatch: pytest.MonkeyPatch, prepared: bool) -> None:
    """Release the float source payloads before measuring a prepared Boolean Dataset."""
    script = measure_compound_xarray_memory
    sources = script._sources
    payloads: list[weakref.ReferenceType[np.ndarray]] = []

    def tracked_sources(time: np.ndarray, cells: int, seed: int) -> dict[str, Any]:
        arrays: dict[str, Any] = sources(time, cells, seed)
        payloads[:] = [weakref.ref(value) for array in arrays.values() for value in array.data.dask.values()]
        return arrays

    def peak(stage: Any, input_bytes: int) -> int:
        gc.collect()
        assert payloads
        assert all((payload() is None) == prepared for payload in payloads)
        return input_bytes + 100

    monkeypatch.setattr(script, "_sources", tracked_sources)
    monkeypatch.setattr(script, "_peak", peak)
    time = np.arange("2000-01", "2001-01", dtype="datetime64[M]")
    script._measure(
        "test",
        (1, 2),
        len(time),
        time,
        lambda arrays: lambda: arrays,
        cadence="monthly",
        prepared=prepared,
    )


def test_memory_measurement_quick_report_is_complete() -> None:
    previous_disable = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        report = measure_compound_xarray_memory.measure(quick=True)
    finally:
        logging.disable(previous_disable)
    assert report["quick"] is True
    assert [stage["stage"] for stage in report["stages"]] == [
        "harmonize",
        "joint_statistics",
        "conditional_probability",
        "bootstrap_dependence",
    ]
    for stage in report["stages"]:
        widths = len(stage["cells"])
        assert len(stage["peak_bytes"]) == len(stage["budget_bytes"]) == len(stage["input_bytes"]) == widths
        # the traced peak includes the stage's own working memory, so it exceeds the inputs alone
        assert all(peak > inputs for peak, inputs in zip(stage["peak_bytes"], stage["input_bytes"], strict=True))
        assert stage["bytes_per_cell"] > 0
        assert stage["fixed_bytes_per_task"] >= 0
        assert set(stage["max_cells_per_task"]) == {"256 MiB", "1 GiB"}
        assert stage["max_cells_per_task"]["1 GiB"] >= stage["max_cells_per_task"]["256 MiB"]
    assert json.loads(json.dumps(report)) == report


requires_requests = pytest.mark.skipif(
    prepare_noaa_eddi_fixtures is None,
    reason="requests not installed (outside prepare_noaa_eddi_fixtures.py's own dependency declaration)",
)


@requires_requests
def test_download_master_table_limits_requests_to_noaa(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fixture downloader must not follow URLs outside NOAA PSL."""
    assert prepare_noaa_eddi_fixtures is not None
    post = Mock(return_value=Mock(text='<iframe src="/eddi/result">'))
    get = Mock(side_effect=[Mock(text='<a href="/eddi/master.table">'), Mock(text="table")])
    monkeypatch.setattr(prepare_noaa_eddi_fixtures.requests, "post", post)
    monkeypatch.setattr(prepare_noaa_eddi_fixtures.requests, "get", get)

    assert prepare_noaa_eddi_fixtures._download_master_table() == "table"

    calls = [post.call_args, *get.call_args_list]
    assert [call.args[0] for call in calls] == [
        "https://psl.noaa.gov/cgi-bin/eddi_int/eddi.ts.pl",
        "https://psl.noaa.gov/eddi/result",
        "https://psl.noaa.gov/eddi/master.table",
    ]
    assert all(call.kwargs["allow_redirects"] is False for call in calls)


@requires_requests
def test_download_master_table_rejects_external_iframe(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fixture downloader must reject an iframe outside NOAA PSL."""
    assert prepare_noaa_eddi_fixtures is not None
    post = Mock(return_value=Mock(text='<iframe src="https://example.com/result">'))
    get = Mock()
    monkeypatch.setattr(prepare_noaa_eddi_fixtures.requests, "post", post)
    monkeypatch.setattr(prepare_noaa_eddi_fixtures.requests, "get", get)

    with pytest.raises(ValueError, match="NOAA URL must use https://psl.noaa.gov"):
        prepare_noaa_eddi_fixtures._download_master_table()

    get.assert_not_called()


def test_read_missing_llms_source_names_file_and_source_lists() -> None:
    """Missing llms.txt source documents should report the bad path and lists."""
    missing_path = "docs/does-not-exist.md"

    with pytest.raises(FileNotFoundError) as exc_info:
        generate_llms_txt._read(missing_path)

    message = str(exc_info.value)
    assert missing_path in message
    assert "SUMMARY_FILES" in message
    assert "FULL_FILES" in message


@pytest.mark.parametrize(
    ("output", "sources"),
    [
        (Path("llms.txt"), generate_llms_txt.SUMMARY_FILES),
        (Path("llms-full.txt"), generate_llms_txt.FULL_FILES),
    ],
)
def test_llms_bundle_matches_configured_sources(output: Path, sources: list[str]) -> None:
    """Committed llms bundles should exactly match their configured sources."""
    assert (ROOT / output).read_text(encoding="utf-8") == generate_llms_txt._render(sources), (
        f"{output} is stale relative to {sources}. Regenerate with: uv run scripts/generate_llms_txt.py"
    )


def test_section_resolves_relative_links_from_repository_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bundled links should resolve from the repository root, not the source directory."""
    monkeypatch.setattr(generate_llms_txt, "ROOT", tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text(
        "[ADR](adr/0003.md) [root](../README.md) [web](https://example.com) [anchor](#chunking)\n"
        '[titled](adr/0004.md "ADR title")\n',
        encoding="utf-8",
    )

    section = generate_llms_txt._section("docs/guide.md")

    assert "[ADR](docs/adr/0003.md)" in section
    assert "[root](README.md)" in section
    assert "[web](https://example.com)" in section
    assert "[anchor](#chunking)" in section
    assert '[titled](docs/adr/0004.md "ADR title")' in section


def test_render_builds_header_and_ordered_sections(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_render should emit the fixed preamble followed by sections in source order."""
    monkeypatch.setattr(generate_llms_txt, "ROOT", tmp_path)
    (tmp_path / "a.md").write_text("Content A\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("Content B\n", encoding="utf-8")

    result = generate_llms_txt._render(["a.md", "b.md"])
    lines = result.splitlines()

    assert lines[0] == "# climate_indices"
    assert lines[1] == ""
    assert lines[2] == (
        "Python tools for drought, fire weather, flood potential, energy, and power-system reliability."
    )
    assert lines[3] == ""
    assert lines[4] == "Generated by `uv run scripts/generate_llms_txt.py` from committed repository documentation."
    assert "## a.md\n\nContent A\n" in result
    assert "## b.md\n\nContent B\n" in result
    assert result.index("## a.md") < result.index("## b.md")


def test_render_strips_trailing_blank_lines_and_whitespace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_render should end with exactly one trailing newline and no trailing whitespace."""
    monkeypatch.setattr(generate_llms_txt, "ROOT", tmp_path)
    (tmp_path / "doc.md").write_text("Trailing space line.   \n\n\n", encoding="utf-8")

    result = generate_llms_txt._render(["doc.md"])

    assert "Trailing space line.   " not in result
    assert "Trailing space line." in result
    assert result.endswith("\n")
    assert not result.endswith("\n\n")


def test_render_preserves_internal_blank_lines_between_sections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_render must preserve blank lines inside a source file, not just strip trailing ones."""
    monkeypatch.setattr(generate_llms_txt, "ROOT", tmp_path)
    (tmp_path / "doc.md").write_text("Para one.\n\nPara two.\n", encoding="utf-8")

    result = generate_llms_txt._render(["doc.md"])

    assert "## doc.md\n\nPara one.\n\nPara two.\n" in result


def test_render_repeats_section_for_duplicate_source_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_render must not deduplicate sources; each entry renders its own section."""
    monkeypatch.setattr(generate_llms_txt, "ROOT", tmp_path)
    (tmp_path / "doc.md").write_text("Body.\n", encoding="utf-8")

    result = generate_llms_txt._render(["doc.md", "doc.md"])

    assert result.count("## doc.md") == 2


def test_render_with_no_sources_returns_only_preamble(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty source list should still render the fixed preamble with no sections."""
    monkeypatch.setattr(generate_llms_txt, "ROOT", tmp_path)

    result = generate_llms_txt._render([])

    assert "## " not in result
    assert result.startswith("# climate_indices")
    assert result.endswith("\n")
    assert not result.endswith("\n\n")


def test_render_propagates_missing_source_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_render should surface the same FileNotFoundError raised by _read."""
    monkeypatch.setattr(generate_llms_txt, "ROOT", tmp_path)

    with pytest.raises(FileNotFoundError, match="missing.md"):
        generate_llms_txt._render(["missing.md"])


def test_write_persists_render_output_to_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_write should write exactly what _render produces for the same sources."""
    monkeypatch.setattr(generate_llms_txt, "ROOT", tmp_path)
    (tmp_path / "doc.md").write_text("Hello, world.\n", encoding="utf-8")

    generate_llms_txt._write("out.txt", ["doc.md"])

    written = (tmp_path / "out.txt").read_text(encoding="utf-8")
    assert written == generate_llms_txt._render(["doc.md"])
