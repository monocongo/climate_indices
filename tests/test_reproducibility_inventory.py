"""The artifact inventory of the reproducibility package must keep matching the repository (issue #1641)."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "research" / "reference-papers" / "reproducibility.md"
# The rows that name no digest: the release tag, the two lock files, a pin by git commit only, and an output not kept.
NO_DIGEST = {"E1", "E2", "E3", "I18", "R24"}

_LINES = DOC.read_text(encoding="utf-8").splitlines()
_HEADER = next(index for index, line in enumerate(_LINES) if line.startswith("| Id |"))
# Every row-shaped line in the section is an inventory row, even one that lost its leading pipe or follows a blank
# line, so a malformed row is checked rather than skipped; the structure test below fails on it.
_END = next((index for index in range(_HEADER, len(_LINES)) if _LINES[index].startswith("## ")), len(_LINES))
_ROW_LINES = [line for line in _LINES[_HEADER + 2 : _END] if re.match(r"\s*\|?\s*[EIR]\d+[a-z]?\s*\|", line)]
ROWS = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in _ROW_LINES]


def _paths(cell: str) -> list[Path]:
    """The repository paths in a cell. Only paths are backticked there; external locations are links."""
    return [ROOT / token for token in re.findall(r"`([^`]+)`", cell)]


def _file_sha256(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha256(gzip.decompress(data) if path.suffix == ".gz" else data).hexdigest()


def _objects(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        yield node
        node = list(node.values())
    if isinstance(node, list):
        for child in node:
            yield from _objects(child)


def test_inventory_is_a_table_of_unique_seven_column_rows() -> None:
    assert ROWS
    assert _ROW_LINES == _LINES[_HEADER + 2 : _HEADER + 2 + len(_ROW_LINES)]  # one unbroken run under the header
    assert all(line.startswith("|") for line in _ROW_LINES)
    assert all(len(row) == 7 for row in ROWS)
    assert all(re.fullmatch(r"[EIR]\d+[a-z]?", row[0]) for row in ROWS), [row[0] for row in ROWS]
    assert len({row[0] for row in ROWS}) == len(ROWS)


@pytest.mark.parametrize("row", ROWS, ids=[row[0] for row in ROWS])
def test_inventory_row_matches_repository(row: list[str]) -> None:
    row_id, artifact, _, _, where, sha256, record = row
    located, recorded = _paths(where), _paths(record)
    missing = [path.relative_to(ROOT) for path in (*located, *recorded) if not path.exists()]
    assert not missing, f"missing: {missing}"
    assert (sha256 == "—") == (row_id in NO_DIGEST), f"{row_id}: a digest is required unless the row is in NO_DIGEST"
    if sha256 == "—":
        return
    assert re.fullmatch(r"[0-9a-f]{64}", sha256), sha256
    if len(located) == 1 and located[0].is_file():
        assert _file_sha256(located[0]) == sha256
        return
    # a directory, or an artifact that is not committed: the digest must be the one its record states
    assert recorded, "a digest that no committed file can check needs a record"
    text = recorded[0].read_text(encoding="utf-8")
    assert sha256 in text
    size = re.search(r"([\d,]{5,}) bytes", artifact)
    if recorded[0].suffix == ".json" and size:
        # a JSON record that pairs digests with sizes must pair this digest with this artifact's size
        pairs = {
            (item["sha256"], item["size"]) for item in _objects(json.loads(text)) if {"sha256", "size"} <= item.keys()
        }
        if sha256 in {digest for digest, _ in pairs}:
            assert (sha256, int(size[1].replace(",", ""))) in pairs
    # ponytail: any other record is a substring search, so two digests swapped within one script or document pass
