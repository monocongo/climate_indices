"""Fail when manuscript text quotes a number the numbers ledger does not hold (REFIMPL-40, issue 1642).

    uv run python intercomparison/figures/check_numbers.py draft.tex [--ledger numbers.json]

A number in a ``.tex`` file passes when it is written as ``\\ledger{key}`` with a key the ledger
holds, when it equals a value the ledger prints, or when the file lists it on a
``% ledger-allow:`` line (years, registered thresholds, counts of figures). Comments, citations,
cross-references, labels, file inputs, package and environment names are not scanned.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

LEDGER = Path(__file__).resolve().parents[2] / "docs/research/reference-papers/manuscript-2/numbers.json"
# LaTeX scientific notation, as _pipeline.sig writes it, becomes one token (4.22e-12), so the
# exponent of a ledger value does not make its digits a known number.
SCIENTIFIC = re.compile(r"(\d+(?:\.\d+)?)\s*\\times\s*10\^\{(-?\d+)\}")
NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?:e-?\d+)?(?!\w)")
ALLOW = re.compile(r"^\s*%\s*ledger-allow:(.*)$")
COMMENT = re.compile(r"(?<!\\)%.*")
KEYED = re.compile(r"\\ledger\{([^}]*)\}")
SKIPPED = re.compile(
    r"\\(?:[a-zA-Z]*cite[a-zA-Z]*|[a-zA-Z]*ref|label|input|include|includegraphics|usepackage|documentclass"
    r"|begin|end|url)(?![a-zA-Z])\*?(?:\[[^\]]*\])*(?:\{[^}]*\})?"
)


def _tokens(text: str) -> str:
    return SCIENTIFIC.sub(r"\1e\2", text)


def problems(text: str, entries: dict[str, Any]) -> list[str]:
    """One message per unknown ledger key or unlisted number in ``text``."""
    printed = {number for entry in entries.values() for number in NUMBER.findall(_tokens(entry["text"]))}
    lines = text.splitlines()
    allowed = {number for line in lines if (match := ALLOW.match(line)) for number in match.group(1).split()}
    found = []
    for lineno, line in enumerate(lines, 1):
        line = COMMENT.sub("", line)
        found += [f"line {lineno}: unknown ledger key {key!r}" for key in KEYED.findall(line) if key not in entries]
        line = _tokens(SKIPPED.sub(" ", KEYED.sub(" ", line)))
        found += [
            f"line {lineno}: {number} is not in the ledger"
            for number in NUMBER.findall(line)
            if number not in printed and number not in allowed
        ]
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    args = parser.parse_args(argv)
    entries = json.loads(args.ledger.read_text(encoding="utf-8"))["entries"]
    status = 0
    for path in args.files:
        for problem in problems(path.read_text(encoding="utf-8"), entries):
            print(f"{path}: {problem}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
