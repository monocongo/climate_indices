"""The committed Palmer worked examples are what the study script computes (#2048)."""

from __future__ import annotations

import calendar
import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from climate_indices import provenance

ROOT = Path(__file__).resolve().parents[1]
PAPERS = ROOT / "docs/research/reference-papers"
RECORD: dict[str, Any] = json.loads((PAPERS / "palmer-worked-examples.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def study() -> ModuleType:
    path = ROOT / "intercomparison/studies/palmer-worked-examples/worked_examples.py"
    spec = importlib.util.spec_from_file_location("palmer_worked_examples", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_end_of_record_overwrite_matches_the_record(study: ModuleType) -> None:
    stored = RECORD["end_of_record_overwrite"]
    computed = study.end_of_record_overwrite()
    assert computed["months_of_zero_before"] == stored["months_of_zero_before"]
    for row, expected in zip(computed["months"], stored["months"], strict=True):
        # the record holds six decimals, so a value near a rounding edge may move by one unit
        assert row == pytest.approx(expected, rel=0, abs=1.1e-6)


def test_only_the_fifth_month_is_overwritten() -> None:
    months = RECORD["end_of_record_overwrite"]["months"]
    assert [row["month"] for row in months if row["pdsi_old_rule"] != row["pdsi_library"]] == [5]
    assert (months[4]["pdsi_library"], months[4]["pdsi_old_rule"]) == (1.0, -0.618839)
    assert all(row["pdsi_before_final_write"] == row["pdsi_library"] for row in months)


def test_the_document_prints_the_values_of_the_record() -> None:
    lines = (PAPERS / "palmer-worked-examples.md").read_text(encoding="utf-8").replace("**", "").splitlines()
    for row in RECORD["end_of_record_overwrite"]["months"]:
        values = [row[name] for name in ("pdsi_before_final_write", "pdsi_old_rule", "pdsi_library")]
        assert f"| {row['month']} | {row['z']} | " + " | ".join(f"{value:.6f}" for value in values) + " |" in lines
    calibration = RECORD["calibration"]
    smallest = calibration["smallest_precipitation_sum"]
    month = calendar.month_name[smallest["calendar_month"]]
    assert f"| Moisture supply, 60-year sum | 0 | {calibration['smallest_supply_sum_in']} in |" in lines
    assert f"| Mean absolute departure | 0 | {calibration['smallest_mean_departure_in']} in |" in lines
    assert (
        f"| Precipitation, 60-year sum | 0 | {smallest['inches']} in (division {smallest['division']}, {month}) |"
        in lines
    )
    total = f"{calibration['calendar_months']:,} calendar months of the {calibration['divisions']} divisions"
    assert any(total in line for line in lines)


def test_the_old_rule_changes_the_months_that_the_fixture_record_names(study: ModuleType) -> None:
    """Mechanism F on real data: the #1665 fix changed PDSI and PHDI in as many months as the fixture's record says.

    The six-month example holds back one month only, so it cannot tell the last run's length from a running maximum.
    """
    old: Any = study._tools().build_pdi_variant(("F",))
    divisions = sorted(path for path in study.FIXTURE.iterdir() if path.is_dir())
    z, pdsi, phdi = (
        np.stack([np.load(path / f"{name}.npy") for path in divisions], axis=1) for name in ("zindex", "pdsi", "phdi")
    )
    result = old.calculate(z.reshape(-1, 12, len(divisions)), old.PdiDurationFactors.from_defaults())
    counts = []
    for computed, committed in ((result.pdsi, pdsi), (result.phdi, phdi)):
        changed = np.abs(np.asarray(computed).reshape(z.shape) - committed) > 5e-5  # the fixture's own tolerance
        counts.append((int(changed.sum()), int(changed.any(axis=0).sum())))
    assert counts == [(177, 51), (24, 14)]
    notes = json.loads((study.FIXTURE / "provenance.json").read_text(encoding="utf-8"))["notes"]
    assert "pdsi.npy changed for 177 months in 51 divisions and phdi.npy for 24 in 14 (both #1665)" in notes


def test_calibration_zeros_match_the_record(study: ModuleType) -> None:
    computed, stored = study.calibration_zeros(), dict(RECORD["calibration"])
    smallest, expected = computed.pop("smallest_precipitation_sum"), stored.pop("smallest_precipitation_sum")
    assert smallest.pop("inches") == pytest.approx(expected["inches"], rel=0, abs=1.1e-4)
    assert (smallest["division"], smallest["calendar_month"]) == (expected["division"], expected["calendar_month"])
    for name in ("smallest_supply_sum_in", "smallest_mean_departure_in"):
        assert computed.pop(name) == pytest.approx(stored.pop(name), rel=0, abs=1.1e-4)
    assert computed == stored
    assert (stored["divisions"], stored["zero_supply"], stored["zero_mean_departure"]) == (344, 0, 0)
    assert expected["inches"] == 1.03


def test_provenance_record_is_from_the_release_and_repeats(study: ModuleType) -> None:
    stored = RECORD["provenance"]
    assert RECORD["release"] == stored["software"]["version"] == study.RELEASE
    assert stored["software"]["git_commit"] == study.COMMIT == "e27bcd9a876d152bc6275bd92c6f976d0b40edc4"
    assert stored["software"]["git_dirty"] is False
    assert stored["schema_version"] == "1.0.0"  # the release's own; a later library can write a newer one
    # the identifier is the digest of the rest of the record, so an edit by hand to any field shows
    content = json.dumps(
        {name: value for name, value in stored.items() if name != "record_id"}, sort_keys=True, separators=(",", ":")
    )
    assert stored["record_id"] == "sha256:" + hashlib.sha256(content.encode("ascii")).hexdigest()

    computed = study.provenance_record()
    # software, backend, created and record_id describe the run, so they differ in this checkout
    assert computed.keys() == stored.keys()
    for name in ("schema", "operation", "parameters", "inputs"):
        assert computed[name] == stored[name], name


@pytest.mark.parametrize("difference", [{"version": "3.4.0"}, {"git_commit": "0" * 40}, {"git_dirty": True}])
def test_the_writer_refuses_any_build_but_the_release(
    study: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, difference: dict[str, Any]
) -> None:
    release = {"version": study.RELEASE, "git_commit": study.COMMIT, "git_dirty": False}
    monkeypatch.setattr(study, "software_identity", lambda: release | difference)
    monkeypatch.setattr(study, "RECORD", tmp_path / "record.json")
    with pytest.raises(SystemExit, match="clean build"):
        study.main()
    assert not study.RECORD.exists()


def test_the_writer_accepts_the_release_and_writes_every_section(
    study: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    release = {"version": study.RELEASE, "git_commit": study.COMMIT, "git_dirty": False}
    monkeypatch.setattr(study, "software_identity", lambda: release)
    monkeypatch.setattr(study, "RECORD", tmp_path / "record.json")
    assert study.main() == 0
    written = json.loads(study.RECORD.read_text(encoding="utf-8"))
    assert written.keys() == RECORD.keys()
    for section in ("end_of_record_overwrite", "calibration", "provenance"):
        assert written[section].keys() == RECORD[section].keys(), section


def test_fields_the_user_gave_are_absent_without_with_source(study: ModuleType) -> None:
    """The document's split: identifiers and checksum exist only because the script supplied them."""
    labeled = study._source("precips")
    plain = labeled.drop_attrs()
    given = {"identifiers", "checksum", "source"}
    assert given <= provenance.describe_input("precips", labeled).keys()
    assert not given & provenance.describe_input("precips", plain).keys()


def test_ledger_entry_names_the_sequence_and_an_existing_test() -> None:
    rows = json.loads((PAPERS / "palmer-discrepancies.json").read_text(encoding="utf-8"))
    (entry,) = [row for row in rows if row["id"] == "P29-F"]
    assert entry["reduced_input"]["sequence"] == "palmer-worked-examples.json"
    path, name = entry["reduced_input"]["test"].split("::")
    assert name.startswith("test_")
    assert f"def {name}(" in (ROOT / path).read_text(encoding="utf-8")
