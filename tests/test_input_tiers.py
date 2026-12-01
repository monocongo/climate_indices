"""Tests for the reference-implementation benchmark input tiers (issue #1612)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import jsonschema
import pytest

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_DIR = ROOT / "intercomparison" / "inputs" / "t1"
INPUTS_DOC = ROOT / "docs" / "research" / "reference-papers" / "inputs.md"
TIERS = ("T0", "T1", "T1b", "T2", "T3", "T4")
SUBSET_PATTERNS = {
    "precip": "tests/fixture/palmer/*/precips.npy",
    "pet": "tests/fixture/palmer/*/pet.npy",
    "temp": "tests/fixture/palmer/*/temps.npy",
    "awc": "tests/fixture/palmer_awc.json",
}


def _digest(paths: list[Path]) -> str:
    """SHA-256 of ``shasum -a 256`` output over repository-relative paths in sorted order."""
    names = sorted(path.relative_to(ROOT).as_posix() for path in paths)
    listing = "".join(f"{hashlib.sha256((ROOT / name).read_bytes()).hexdigest()}  {name}\n" for name in names)
    return hashlib.sha256(listing.encode()).hexdigest()


def _subset_files(subset: str) -> list[Path]:
    return list(ROOT.glob(SUBSET_PATTERNS[subset]))


def test_t1_manifest_validates_against_provenance_schema() -> None:
    schema = json.loads((ROOT / "tests" / "fixture" / "provenance_schema.json").read_text())
    jsonschema.validate(json.loads((MANIFEST_DIR / "provenance.json").read_text()), schema)


@pytest.mark.parametrize("subset", SUBSET_PATTERNS)
def test_t1_subset_matches_recorded_checksum(subset: str) -> None:
    recorded = json.loads((MANIFEST_DIR / "checksums.json").read_text())[subset]
    files = _subset_files(subset)
    assert len(files) == recorded["files"]
    assert _digest(files) == recorded["sha256"]


def test_t1_tier_checksum_covers_every_subset() -> None:
    recorded = json.loads((MANIFEST_DIR / "checksums.json").read_text())
    provenance = json.loads((MANIFEST_DIR / "provenance.json").read_text())
    assert set(recorded) == set(SUBSET_PATTERNS), "checksums.json and SUBSET_PATTERNS name different subsets"
    assert _digest([path for subset in recorded for path in _subset_files(subset)]) == provenance["checksum_sha256"]


def test_every_tier_states_a_selection_rule() -> None:
    sections = re.split(r"^## ", INPUTS_DOC.read_text(encoding="utf-8"), flags=re.MULTILINE)[1:]
    by_tier = {section.partition(":")[0]: section for section in sections}
    assert len(by_tier) == len(sections), "two sections share a tier name"
    for tier in TIERS:
        assert "**Selection rule.**" in by_tier[tier], tier
        body = by_tier[tier].partition("**Selection rule.**")[2].split("\n**")[0]
        assert body.strip(), tier
