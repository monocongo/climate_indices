"""The artifact inventory of the reproducibility package must keep matching the repository (issue #1641)."""

from __future__ import annotations

import gzip
import hashlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "research" / "reference-papers" / "reproducibility.md"
LINES = [line for line in DOC.read_text(encoding="utf-8").splitlines() if re.match(r"\| [EIR]\d+ \|", line)]
ROWS = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in LINES]


def _paths(cell: str) -> list[Path]:
    """The repository paths in a cell. Only paths are backticked there; external locations are links."""
    return [ROOT / token for token in re.findall(r"`([^`]+)`", cell)]


def _file_sha256(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha256(gzip.decompress(data) if path.suffix == ".gz" else data).hexdigest()


def test_every_inventory_line_is_a_seven_column_row() -> None:
    assert LINES
    assert all(len(row) == 7 for row in ROWS)


@pytest.mark.parametrize("row", ROWS, ids=[row[0] for row in ROWS])
def test_inventory_row_matches_repository(row: list[str]) -> None:
    _, _, _, _, where, sha256, record = row
    located, recorded = _paths(where), _paths(record)
    missing = [path.relative_to(ROOT) for path in (*located, *recorded) if not path.exists()]
    assert not missing, f"missing: {missing}"
    if sha256 == "—":
        return
    assert re.fullmatch(r"[0-9a-f]{64}", sha256), sha256
    if len(located) == 1 and located[0].is_file():
        assert _file_sha256(located[0]) == sha256
    else:
        # a directory, or an artifact that is not committed: the digest must be the one its record states
        assert recorded, "a digest that no committed file can check needs a record"
        assert sha256 in recorded[0].read_text(encoding="utf-8")
