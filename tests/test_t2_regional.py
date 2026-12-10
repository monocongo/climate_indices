"""Tests for the T2 regional-grid input subset tooling (issue #1719)."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import jsonschema
import pytest

ROOT = Path(__file__).resolve().parent.parent
T2_DIR = ROOT / "intercomparison" / "inputs" / "t2"
INPUTS_DOC = ROOT / "docs" / "research" / "reference-papers" / "inputs.md"
SUBSETS = ("morocco-chirps3", "acf-gridmet")


def _load() -> ModuleType:
    path = ROOT / "intercomparison" / "t2_regional.py"
    spec = importlib.util.spec_from_file_location("t2_regional", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["t2_regional"] = module
    spec.loader.exec_module(module)
    return module


t2 = _load()


def _record(subset: str) -> dict[str, Any]:
    return json.loads((T2_DIR / subset / "provenance.json").read_text())


@pytest.mark.parametrize("subset", SUBSETS)
def test_t2_record_validates_and_names_its_terms(subset: str) -> None:
    schema = json.loads((ROOT / "tests" / "fixture" / "provenance_schema.json").read_text())
    record = _record(subset)
    jsonschema.validate(record, schema)
    # the ticket asks for the licence terms, and a citation to attribute under them
    assert {"license", "citation", "doi"} <= set(record)
    assert any(
        line.startswith(f"| `T2/{subset}` |") and record["checksum_sha256"] in line
        for line in INPUTS_DOC.read_text(encoding="utf-8").splitlines()
    )


def test_t2_preserves_the_earlier_digests() -> None:
    benchmarks = (ROOT / "benchmarks" / "README.md").read_text(encoding="utf-8")
    assert _record("morocco-chirps3")["checksum_sha256"] in benchmarks
    pilot = json.loads((ROOT / "docs" / "research" / "earthengine-pilot-results" / "pilot-metrics.json").read_text())
    # The current gridMET digest can change, but a dated amendment must retain the pilot digest.
    assert pilot["collections"]["daily_input_sha256"] in INPUTS_DOC.read_text(encoding="utf-8")


def test_chirps_matches_only_the_recorded_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    good = tmp_path / "chirps.nc"
    good.write_bytes(b"some bytes")
    digest = hashlib.sha256(b"some bytes").hexdigest()
    assert t2.file_sha256(good) == digest

    monkeypatch.setattr(t2, "recorded_digest", lambda subset: digest)
    assert t2.main(["verify", "--chirps", str(good)]) == 0
    assert f"morocco-chirps3: MATCH {digest}" in capsys.readouterr().out

    bad = tmp_path / "altered.nc"
    bad.write_bytes(b"some bytez")
    assert t2.main(["verify", "--chirps", str(bad)]) == 1
    out = capsys.readouterr().out
    assert f"MISMATCH, recorded {digest}" in out
    assert hashlib.sha256(b"some bytez").hexdigest() in out


def test_gridmet_compares_values_and_ignores_the_asset_revision(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorded = _record("acf-gridmet")["checksum_sha256"]
    reads = {"revision": "2030-01-01T00:00:00Z", "values_sha256": recorded}
    monkeypatch.setattr(t2, "read_gridmet_meta", lambda: reads)
    assert t2.main(["verify", "--gridmet"]) == 0
    out = capsys.readouterr().out
    assert "acf-gridmet: MATCH" in out
    assert "asset revision 2030-01-01T00:00:00Z when this read was made (not compared)" in out

    reads["values_sha256"] = "0" * 64
    assert t2.main(["verify", "--gridmet"]) == 1
    assert "acf-gridmet: MISMATCH" in capsys.readouterr().out


@pytest.mark.parametrize("chirps_matches", [True, False])
def test_check_of_both_subsets_requires_both_to_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], chirps_matches: bool
) -> None:
    file = tmp_path / "chirps.nc"
    file.write_bytes(b"x" if chirps_matches else b"y")
    digests = {
        "morocco-chirps3": hashlib.sha256(b"x").hexdigest(),
        "acf-gridmet": _record("acf-gridmet")["checksum_sha256"],
    }
    monkeypatch.setattr(t2, "recorded_digest", digests.__getitem__)
    monkeypatch.setattr(t2, "read_gridmet_meta", lambda: {"revision": "r", "values_sha256": digests["acf-gridmet"]})
    assert t2.main(["verify", "--chirps", str(file), "--gridmet"]) == int(not chirps_matches)
    out = capsys.readouterr().out
    assert f"morocco-chirps3: {'MATCH' if chirps_matches else 'MISMATCH'}" in out
    assert "acf-gridmet: MATCH" in out


def _providers(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "intercomparison"))
    return importlib.import_module("providers")


def test_the_pilot_box_and_years_are_the_ones_the_record_describes(monkeypatch: pytest.MonkeyPatch) -> None:
    providers = _providers(monkeypatch)
    # literals, so that editing the pilot's constants without the record fails here and not as a live mismatch
    assert tuple(providers.pilot.PILOT_BBOX) == (-85.7, 29.5, -83.3, 35.0)
    assert tuple(providers.pilot.INPUT_YEARS) == (1980, 2024)
    description = _record("acf-gridmet")["subset_description"]
    assert "-85.7, 29.5, -83.3, 35.0" in description
    assert "January 1980 through December 2024" in description


def test_gridmet_read_goes_through_the_providers_cache_for_the_pilot_box(monkeypatch: pytest.MonkeyPatch) -> None:
    providers = _providers(monkeypatch)
    seen: list[Any] = []

    def fake(bbox: Any) -> tuple[None, dict[str, str]]:
        seen.append(tuple(bbox))
        return None, {"revision": "r", "values_sha256": "d"}

    monkeypatch.setattr(providers, "read_gridmet_inputs", fake)
    assert t2.read_gridmet_meta() == {"revision": "r", "values_sha256": "d"}
    assert seen == [tuple(providers.pilot.PILOT_BBOX)]


def test_a_cache_that_providers_rejects_stops_with_its_message(monkeypatch: pytest.MonkeyPatch) -> None:
    def rejected() -> dict[str, Any]:
        raise RuntimeError(
            "cache.nc does not match its recorded SHA-256; move it out of the cache before reading again"
        )

    monkeypatch.setattr(t2, "read_gridmet_meta", rejected)
    with pytest.raises(SystemExit, match="does not match its recorded SHA-256"):
        t2.main(["verify", "--gridmet"])


@pytest.mark.parametrize(
    ("record", "error"),
    [
        (None, "cannot read the provenance record"),
        ("{", "cannot read the provenance record"),
        ("[]", "invalid checksum_sha256"),
        ("{}", "invalid checksum_sha256"),
        ('{"checksum_sha256": null}', "invalid checksum_sha256"),
        ('{"checksum_sha256": "bad"}', "invalid checksum_sha256"),
    ],
)
def test_invalid_records_stop_before_the_earth_engine_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record: str | None, error: str
) -> None:
    def read() -> dict[str, Any]:
        pytest.fail("the verifier attempted an Earth Engine read")

    if record is not None:
        path = tmp_path / "acf-gridmet" / "provenance.json"
        path.parent.mkdir()
        path.write_text(record, encoding="utf-8")
    monkeypatch.setattr(t2, "T2_DIR", tmp_path)
    monkeypatch.setattr(t2, "read_gridmet_meta", read)
    with pytest.raises(SystemExit, match=error):
        t2.main(["verify", "--gridmet"])


def test_a_subset_is_required_and_an_unreadable_input_or_record_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit) as usage:
        t2.main(["verify"])
    assert usage.value.code == 2

    with pytest.raises(SystemExit, match="No such file"):
        t2.main(["verify", "--chirps", str(tmp_path / "missing.nc")])

    monkeypatch.setattr(t2, "T2_DIR", tmp_path)
    with pytest.raises(SystemExit, match="cannot read the provenance record"):
        t2.recorded_digest("morocco-chirps3")
