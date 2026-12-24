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


def _header_index(lines: list[str]) -> int:
    index = next((position for position, line in enumerate(lines) if line.startswith("| Id |")), None)
    assert index is not None, f"{DOC.name}: no '| Id |' inventory table header"
    return index


_HEADER = _header_index(_LINES)
# The body is every line from the header to the first line that is not a pipe row. A row that lost its leading
# pipe, a wrapped row, or a blank line inside the table ends the body there, so the structure test fails on it
# and no row is filtered out silently.
_END = next((index for index in range(_HEADER, len(_LINES)) if _LINES[index].startswith("## ")), len(_LINES))
_BODY_END = next((index for index in range(_HEADER + 2, _END) if not _LINES[index].startswith("|")), _END)
_ROW_LINES = _LINES[_HEADER + 2 : _BODY_END]
ROWS = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in _ROW_LINES]


def _paths(cell: str) -> list[Path]:
    """The repository paths in a cell. Only paths are backticked there; external locations are links."""
    return [ROOT / token for token in re.findall(r"`([^`]+)`", cell)]


def _file_sha256(path: Path) -> str:
    data = path.read_bytes()
    assert data, f"{path.relative_to(ROOT)}: empty"
    if path.suffix.lower() == ".gz":
        data = gzip.decompress(data)
    return hashlib.sha256(data).hexdigest()


def _objects(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        yield node
        node = list(node.values())
    if isinstance(node, list):
        for child in node:
            yield from _objects(child)


def test_inventory_is_a_table_of_unique_seven_column_rows() -> None:
    assert ROWS
    assert [cell.strip() for cell in _LINES[_HEADER].strip().strip("|").split("|")] == [
        "Id",
        "Artifact",
        "Form",
        "Licence",
        "Where",
        "SHA-256",
        "Record",
    ]
    assert _BODY_END == _END or not _LINES[_BODY_END].strip(), (
        f"line {_BODY_END + 1} interrupts the table: {_LINES[_BODY_END]!r}"
    )
    assert not [index + 1 for index in range(_BODY_END, _END) if _LINES[index].startswith("|")], (
        "a row sits outside the table"
    )
    assert all(len(row) == 7 for row in ROWS)
    assert all(re.fullmatch(r"[EIR]\d+[a-z]?", row[0]) for row in ROWS), [row[0] for row in ROWS]
    assert len({row[0] for row in ROWS}) == len(ROWS)
    # A count, not a second id list: removing an artifact must be a deliberate edit that updates this number.
    assert len(ROWS) == 61, f"the inventory has {len(ROWS)} rows, not 61: add or remove a row on purpose"


@pytest.mark.parametrize("row", ROWS, ids=[row[0] for row in ROWS])
def test_inventory_row_matches_repository(row: list[str]) -> None:
    row_id, artifact, _, _, where, sha256, record = row
    located, recorded = _paths(where), _paths(record)
    outside = [path for path in (*located, *recorded) if not path.resolve().is_relative_to(ROOT)]
    assert not outside, f"{row_id}: not repository paths: {outside}"
    missing = [path.relative_to(ROOT) for path in (*located, *recorded) if not path.exists()]
    assert not missing, f"missing: {missing}"
    if sha256 == "—":
        assert row_id in NO_DIGEST, f"{row_id}: a digest is required"
        return
    assert row_id not in NO_DIGEST, f"{row_id} now has a digest: remove it from NO_DIGEST"
    assert re.fullmatch(r"[0-9a-f]{64}", sha256), sha256
    if len(located) == 1 and located[0].is_file():
        actual = _file_sha256(located[0])
        assert actual == sha256, f"{located[0].relative_to(ROOT)}: doc {sha256}, file {actual}"
        return
    # a directory, or an artifact that is not committed: the digest must be the one its record states
    assert recorded, "a digest that no committed file can check needs a record"
    text = recorded[0].read_text(encoding="utf-8")
    assert sha256 in text, f"{row_id}: the digest is not in {recorded[0].relative_to(ROOT)}"
    size = re.search(r"([\d,]{5,}) bytes", artifact)
    if size:
        # a size the artifact cell states must appear in a record, so the cell cannot drift from its source
        number = size[1].replace(",", "")
        assert any(
            re.search(rf"(?<!\d){number}(?!\d)", path.read_text(encoding="utf-8").replace(",", "")) for path in recorded
        ), f"{row_id}: the artifact cell says {size[1]} bytes and no record states that size"
    if recorded[0].suffix == ".json" and size:
        # a JSON record that pairs digests with sizes must pair this digest with this artifact's size
        pairs = {
            (item["sha256"], item["size"]) for item in _objects(json.loads(text)) if {"sha256", "size"} <= item.keys()
        }
        if sha256 in {digest for digest, _ in pairs}:
            assert (sha256, int(size[1].replace(",", ""))) in pairs
    # ponytail: any other record is a substring search, so two digests swapped within one script or document pass


def test_palmer_discrepancies_match_the_study_records() -> None:
    rows = json.loads((DOC.parent / "palmer-discrepancies.json").read_text(encoding="utf-8"))
    text = (DOC.parent / "discrepancy-ledger.md").read_text(encoding="utf-8")
    ledger = [
        (match["id"], match["fields"], section)
        for section in text.split("\n## ")
        for match in re.finditer(
            r"^\| (?P<id>(?:P29|P31|G37|P46|P48)-\w+)(?=\s)[^|]* \| (?P<fields>.*) \|$", section, re.M
        )
    ]
    entries = {row_id: (fields, section) for row_id, fields, section in ledger}
    assert len(entries) == len(ledger) == len(rows) == 29, "a duplicate or missing ledger row"
    assert entries.keys() == {row["id"] for row in rows}
    assert {row["finding"] for row in rows} <= entries.keys()
    for row in rows:
        fields, section = entries[row["id"]]
        expected = " | ".join(row[f] for f in ("comparison", "configuration", "size", "cause", "history"))
        assert fields == expected, row["id"]
        assert re.search(rf"[Ss]tudy \[#{row['issue']}\]", section), row["id"]
        declaration = section.split("\n\n")[1]  # the paragraph under the heading names the study and its report
        assert re.findall(r"\]\(([^)]+\.md)\)", declaration) == [row["reproduction"]], row["id"]
    header, _, *counts = text.split("| Package | ", 1)[1].split("\n\n", 1)[0].splitlines()
    assert {row["disposition"] for row in rows} <= set(header.split(" | ")[:-2])
    packages = [line.strip("|").split(" | ")[0].strip() for line in counts]
    assert sorted(packages) == sorted({row["package"] for row in rows} | {"Total"})
    for line in counts:
        package, *numbers = line.strip("|").split(" | ")
        subset = [row for row in rows if package.strip() in ("Total", row["package"])]
        expected = [sum(row["disposition"] == label for row in subset) for label in header.split(" | ")[:-2]]
        assert list(map(int, numbers)) == [*expected, len(subset), len({row["finding"] for row in subset})]
