"""Tests for the reference-implementation benchmark input tiers (issue #1612)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import jsonschema
import numpy as np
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


# NCEI climdiv-tmpcdv-v1.0.0-20261105, degrees F: the 47 values at or below -10.0 F that T1 version 1.0.0 stored
# without their minus sign (issue #1722).
_COLD_TEMPS = [
    ("2101", 1912, 1, -13.7),
    ("2101", 1929, 1, -11.3),
    ("2101", 1936, 1, -10.6),
    ("2101", 1936, 2, -13.1),
    ("2101", 1937, 1, -10.2),
    ("2101", 1950, 1, -10.8),
    ("2101", 1966, 1, -10.1),
    ("2102", 1912, 1, -13.8),
    ("2102", 1929, 1, -10.1),
    ("2103", 1912, 1, -13.3),
    ("2403", 1916, 1, -10.4),
    ("2403", 1936, 2, -11.3),
    ("2403", 1950, 1, -12.2),
    ("2406", 1916, 1, -10.1),
    ("2406", 1936, 2, -14.0),
    ("2406", 1950, 1, -13.0),
    ("3201", 1916, 1, -10.8),
    ("3201", 1936, 2, -16.2),
    ("3201", 1937, 1, -11.6),
    ("3201", 1950, 1, -16.0),
    ("3202", 1916, 1, -11.3),
    ("3202", 1936, 1, -11.3),
    ("3202", 1936, 2, -16.9),
    ("3202", 1937, 1, -11.7),
    ("3202", 1950, 1, -15.2),
    ("3202", 1966, 1, -10.0),
    ("3202", 1982, 1, -11.3),
    ("3203", 1907, 1, -10.0),
    ("3203", 1912, 1, -12.1),
    ("3203", 1929, 1, -10.1),
    ("3203", 1936, 1, -12.6),
    ("3203", 1936, 2, -15.8),
    ("3203", 1937, 1, -11.8),
    ("3203", 1950, 1, -15.0),
    ("3203", 1966, 1, -11.2),
    ("3203", 1982, 1, -11.1),
    ("3204", 1936, 2, -13.5),
    ("3204", 1950, 1, -11.8),
    ("3205", 1936, 2, -15.0),
    ("3205", 1937, 1, -10.3),
    ("3205", 1950, 1, -12.6),
    ("3206", 1936, 2, -13.1),
    ("3206", 1950, 1, -10.8),
    ("3207", 1936, 2, -10.6),
    ("3208", 1936, 2, -13.8),
    ("3208", 1950, 1, -10.2),
    ("3209", 1936, 2, -11.2),
]
_TEMPS_ROOT = ROOT / "tests" / "fixture" / "palmer"


def _temps(division: str) -> np.ndarray:
    return np.load(_TEMPS_ROOT / division / "temps.npy", allow_pickle=True)


@pytest.mark.parametrize("division", sorted({cell[0] for cell in _COLD_TEMPS}))
def test_t1_temp_keeps_the_minus_sign_of_cold_months(division: str) -> None:
    values = _temps(division)
    for _, year, month, expected in (cell for cell in _COLD_TEMPS if cell[0] == division):
        assert float(str(values[(year - 1895) * 12 + month - 1]).split()[0]) == expected, (division, year, month)


def test_t1_temp_has_no_stray_trailing_minus() -> None:
    """A trailing ``-`` is a sign split off in parsing; ``float(str(v).split()[0])`` would drop it."""
    stray = [
        (path.parent.name, index)
        for path in sorted(_TEMPS_ROOT.glob("*/temps.npy"))
        for index, value in enumerate(_temps(path.parent.name))
        if str(value).strip().endswith("-")
    ]
    assert stray == []
